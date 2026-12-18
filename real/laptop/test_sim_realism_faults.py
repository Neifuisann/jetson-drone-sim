#!/usr/bin/env python3
"""Unit & offline integration tests for Mission 2 SITL realism faults, belly-flow sim & flight profiles.

Run:
  python3 -m unittest -v real/laptop/test_sim_realism_faults.py

Covers:
  1. scripts/sim_belly_flow.py:
     - End-to-end UDP loopback (127.0.0.1 ephemeral port & 14670 wire format) -> real/jetson/belly_vel.py
       BellyVel.velocity() recovery across straight flight, yaw turns (lever_wz), roll/pitch tilt (Ag),
       and noisy (noise_px=0.5) flight.
     - Latency queue (--latency-ms 60) timestamp & delivery timing.
     - White-floor spatial box (--white-floor-box) AND takeoff-relative time --dropout windows ->
       BellyVel.velocity() cleanly gates to None (NaN dx/dy or weak nin < 20) and recovers outside.
     - CLI argument parsing.
  2. scripts/ev_fault_inject.py:
     - Mode 1 (--of-alias): parser, onset ramp vs step, override vs add mode, and exact PX4 EKF2.cpp:2562
       + optical_flow_control.cpp:108,142-143 round-trip verification (including gyro cancellation)
       producing wrong-sign +0.5..+1.1 m/s opposing a -0.8 m/s cruise at q=80..115.
     - Mode 2 (--lidar-jitter-m & --lidar-offset-relock): real scan_loc.GridMap + icp verification
       that shift_scan_ranges shifts ICP pose by exact (dx, dy) (~0.40 m relock), and apply_lidar_jitter
       produces realistic ~5-7 cm ICP pose jitter while keeping rank=3 & high inliers.
     - Mode 3 (--lidar-clutter): real scan_loc.GridMap + icp verification that 25-35 % dynamic
       clutter drops ICP inlier fraction into 0.52..0.74 while keeping rank=3.
     - Mode 5 (--vio-freeze & --points-drop): 4-8 s window parsing & interaction.
     - Mode 6 (--vio-delay-ms 160 --vio-delay-jitter-ms 30): DelayQueue mean lag ~160 ms, spread
       within 130..190 ms, strict FIFO monotonic ordering, original timestamp preservation.
     - Backward-compatibility check for all existing CLI flags & parsers.
  3. scripts/supervisor_flight.py:
     - SCurveLeg exact analytical kinematics (numerical ds/dt == v, dv/dt == a, zero endpoint error).
     - Mode 1 (cruise_alias): crosses white-floor ENU x in [1.8, 8.8] backward at exact -0.80 m/s.
     - Mode 2 (posctl_hover): centred ManualControlSetpoint fields (SOURCE_MAVLINK_0, throttle=0.0,
       roll=pitch=yaw=0.0) at RATE_HZ=20 Hz (>= 10 Hz), verified directly against PositionSupervisor
       entering hover_calm & hover_hold (hover == 1) with nav_state=2 (auto_nav=False).
     - Mode 4 (multizone_excursion): excursion >= 18.0 m (> 10 m) staying <= 0.8 m/s AutoMap speed gate.
     - Mode 6 (stop_go_accel): alternating bursts hitting 1.5-2.5 m/s^2 peak acceleration in both E/W & N/S
       within obstacle-free [-2.8, +2.8] x [-2.2, +2.2] m box.
     - Flight #7 (log27): corridor_yaw_spin (+353 deg stationary spin at 0.324 rad/s inside indoor_corridor_alias
       pure rank=2 core [15, 22] m, corridor-slide legs 16 -> 22 -> 13 m inside rank=2 band [12, 24] m, return
       to rank=3 at 5 m) and alt_mode_override (POSCTL -> 5.6 s ALTCTL SA-down -> POSCTL tracker happy/error paths).
     - Flight #7 belly_flow: --rate-jitter-ms 15, --yaw-blink-prob 0.26 (3-frame burst Markov chain),
       --yaw-spike-prob; ev_fault_inject: --bystander-walk rear-arc sweep (2.06 -> 8.01 m at 180 +- 20 deg).
     - Backward compatibility for existing --profile faults and hover3m CLI flags.
"""
import json
import math
import os
import socket
import sys
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS_DIR = os.path.join(REPO, "scripts")
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LOOPCLOSE_DIR = os.path.join(REPO, "real", "loopclose")
for _d in (SCRIPTS_DIR, JETSON_DIR, LOOPCLOSE_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import sim_belly_flow as sbf  # noqa: E402
import ev_fault_inject as efi  # noqa: E402
import supervisor_flight as sf  # noqa: E402
from belly_vel import BellyVel  # noqa: E402
from pos_supervisor import PositionSupervisor, quat_from_rpy_wxyz  # noqa: E402
import scan_loc  # noqa: E402

CALIB_PATH = os.path.join(JETSON_DIR, "belly_calib.json")


def _quat_flu_enu_from_rpy_frd(roll, pitch, yaw_enu):
    """Build body-FLU -> world-ENU quaternion (x, y, z, w) from FRD roll/pitch and ENU yaw.

    For FRD (x fwd, y right, z down) vs FLU (x fwd, y left, z up):
      roll_flu = +roll_frd, pitch_flu = -pitch_frd, yaw_flu_enu = yaw_enu.
    """
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(-0.5 * pitch), math.sin(-0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw_enu), math.sin(0.5 * yaw_enu)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return (qx, qy, qz, qw)


def _raycast_room_scan(px, py, yaw, n_beams=360, half_x=6.0, half_y=5.0,
                       pillars=((2.5, 2.0, 0.30), (2.5, -2.0, 0.30), (-3.0, 2.2, 0.30)),
                       rmax=8.0):
    """Exact 2D raycast inside a rectangular room with cylindrical pillars (all 4 walls within rmax)."""
    angle_min = -math.pi
    angle_inc = 2.0 * math.pi / n_beams
    ang = angle_min + angle_inc * np.arange(n_beams)
    dx = np.cos(yaw + ang)
    dy = np.sin(yaw + ang)
    r = np.full(n_beams, np.inf, dtype=float)
    # 4 axis-aligned walls
    for xw in (-half_x, half_x):
        m = np.abs(dx) > 1e-6
        t = np.where(m, (xw - px) / np.where(m, dx, 1.0), np.inf)
        yh = py + t * dy
        ok = m & (t > 0.12) & (np.abs(yh) <= half_y + 1e-6)
        r = np.where(ok & (t < r), t, r)
    for yw in (-half_y, half_y):
        m = np.abs(dy) > 1e-6
        t = np.where(m, (yw - py) / np.where(m, dy, 1.0), np.inf)
        xh = px + t * dx
        ok = m & (t > 0.12) & (np.abs(xh) <= half_x + 1e-6)
        r = np.where(ok & (t < r), t, r)
    # Cylindrical pillars
    for cx, cy, rad in pillars:
        ocx, ocy = px - cx, py - cy
        b = 2.0 * (dx * ocx + dy * ocy)
        c = ocx * ocx + ocy * ocy - rad * rad
        disc = b * b - 4.0 * c
        hit = disc >= 0.0
        sq = np.sqrt(np.maximum(0.0, disc))
        t = np.where(hit, (-b - sq) * 0.5, np.inf)
        ok = hit & (t > 0.12)
        r = np.where(ok & (t < r), t, r)
    r = np.where(r <= rmax, r, np.inf)
    return r, angle_min, angle_inc


def _build_room_gridmap(half_x=6.0, half_y=5.0,
                        pillars=((2.5, 2.0, 0.30), (2.5, -2.0, 0.30), (-3.0, 2.2, 0.30))):
    """Build a dense scan_loc.GridMap matching _raycast_room_scan."""
    pts = []
    xs = np.linspace(-half_x, half_x, 401)
    ys = np.linspace(-half_y, half_y, 281)
    for x in xs:
        pts.append((x, -half_y))
        pts.append((x, half_y))
    for y in ys:
        pts.append((-half_x, y))
        pts.append((half_x, y))
    th = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    for cx, cy, rad in pillars:
        for a in th:
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    arr = np.repeat(np.asarray(pts, dtype=float), 3, axis=0)
    g = scan_loc.GridMap.build(arr, res=0.05, min_hits=2)
    return g


class TestSimBellyFlow(unittest.TestCase):
    def test_end_to_end_udp_loopback_recovery_accuracy(self):
        """End-to-end: BellyFlowSim -> real UDP socket -> JSON -> BellyVel.velocity() recovers exact FRD vel."""
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.bind(("127.0.0.1", 0))
        rx.settimeout(1.0)
        port = rx.getsockname()[1]
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sim = sbf.BellyFlowSim(
                calib_path=CALIB_PATH, rate_hz=15.0, latency_ms=60.0, noise_px=0.0, seed=1,
            )
            bv = BellyVel(CALIB_PATH, lat_s=0.06, gate=1.0)

            # Simulate 2.5 s of airborne motion at 100 Hz:
            # Constant heading East (yaw_enu=0 -> body +X = East, body +Y = South),
            # moving at v_frd = (-0.80, +0.35, 0.0) m/s with yaw turn rate wz = +0.25 rad/s and gentle roll/pitch.
            h_true = 1.50
            dt_odom = 0.01
            # Start on ground at z=0.20, then airborne at z=h_true + 0.12 = 1.62
            sim.on_truth(0.0, (0.0, 0.0, 0.20), (0.0, 0.0, 0.0, 1.0))

            vf_cmd, vr_cmd = -0.80, 0.35
            wz_cmd = 0.25  # rad/s FRD (clockwise down -> yaw_enu decreases by wz_cmd)
            roll_cmd, pitch_cmd = 0.06, -0.04
            px, py = 0.0, 0.0
            yaw_enu = 0.0
            errs = []

            for i in range(1, 260):
                t = i * dt_odom
                # Body-FRD vel -> world ENU vel (for small tilt, use exact R_enu_flu!)
                q_flu = _quat_flu_enu_from_rpy_frd(roll_cmd, pitch_cmd, yaw_enu)
                R_ef = sbf.rot_from_quat_xyzw(*q_flu)
                v_flu = np.array([vf_cmd, -vr_cmd, 0.0])
                v_enu = R_ef @ v_flu
                px += float(v_enu[0]) * dt_odom
                py += float(v_enu[1]) * dt_odom
                yaw_enu -= wz_cmd * dt_odom  # FRD +Z is down -> positive gz decreases ENU yaw

                # Feed matching FC attitude, gyro, and EKF velocity (NED) into BellyVel
                # ENU (e, n, u) -> NED (n, e, -u); yaw_ned = pi/2 - yaw_enu
                yaw_ned = math.pi * 0.5 - yaw_enu
                q_ned_wxyz = quat_from_rpy_wxyz(roll_cmd, pitch_cmd, yaw_ned)
                R_ned = np.array([
                    [1 - 2 * (q_ned_wxyz[2] ** 2 + q_ned_wxyz[3] ** 2),
                     2 * (q_ned_wxyz[1] * q_ned_wxyz[2] - q_ned_wxyz[0] * q_ned_wxyz[3]),
                     2 * (q_ned_wxyz[1] * q_ned_wxyz[3] + q_ned_wxyz[0] * q_ned_wxyz[2])],
                    [2 * (q_ned_wxyz[1] * q_ned_wxyz[2] + q_ned_wxyz[0] * q_ned_wxyz[3]),
                     1 - 2 * (q_ned_wxyz[1] ** 2 + q_ned_wxyz[3] ** 2),
                     2 * (q_ned_wxyz[2] * q_ned_wxyz[3] - q_ned_wxyz[0] * q_ned_wxyz[1])],
                    [2 * (q_ned_wxyz[1] * q_ned_wxyz[3] - q_ned_wxyz[0] * q_ned_wxyz[2]),
                     2 * (q_ned_wxyz[2] * q_ned_wxyz[3] + q_ned_wxyz[0] * q_ned_wxyz[1]),
                     1 - 2 * (q_ned_wxyz[1] ** 2 + q_ned_wxyz[2] ** 2)],
                ])
                v_ned = R_ned @ np.array([vf_cmd, vr_cmd, 0.0])
                # Body angular rate for pure world-Z yaw rate wz_cmd under small roll/pitch:
                w_world_ned = np.array([0.0, 0.0, wz_cmd])
                w_body_frd = R_ned.T @ w_world_ned

                bv.on_att(t, q_ned_wxyz)
                bv.on_gyro(t, float(w_body_frd[0]), float(w_body_frd[1]), float(w_body_frd[2]))
                bv.on_lpos(t, float(v_ned[0]), float(v_ned[1]), float(v_ned[2]), h_true, True)

                sim.on_truth(t, (px, py, h_true + 0.12), _quat_flu_enu_from_rpy_frd(roll_cmd, pitch_cmd, yaw_enu), hagl=h_true)
                for pkt in sim.pop_due(t):
                    tx.sendto(json.dumps(pkt).encode(), ("127.0.0.1", port))
                    raw = rx.recv(2048)
                    bv.on_frame(json.loads(raw.decode()))

                if i >= 80 and i % 10 == 0:
                    res = bv.velocity(t)
                    self.assertIsNotNone(res, "BellyVel returned None: %s" % bv.why)
                    vel3, _var3 = res
                    errs.append(math.hypot(vel3[0] - vf_cmd, vel3[1] - vr_cmd))

            self.assertGreater(len(errs), 10)
            self.assertLess(max(errs), 0.03, "Recovered FRD velocity error too large: max=%.4f m/s" % max(errs))
        finally:
            tx.close()
            rx.close()

    def test_white_floor_box_and_dropout_window_gate_to_nan(self):
        """White-floor spatial box and time-window dropout cleanly gate BellyVel.velocity() to None."""
        sim = sbf.BellyFlowSim(
            calib_path=CALIB_PATH, rate_hz=15.0, latency_ms=60.0, noise_px=0.5, seed=7,
            dropout_windows=sbf.parse_windows("4.0-5.0"),
            white_floor_boxes=sbf.parse_boxes("1.8,8.8,-3.2,3.2"),
            weak_nin=0,
        )
        bv = BellyVel(CALIB_PATH, lat_s=0.06, gate=1.0)
        q_ned = quat_from_rpy_wxyz(0.0, 0.0, math.pi * 0.5)
        q_flu = (0.0, 0.0, 0.0, 1.0)
        h_true = 1.5
        sim.on_truth(0.0, (0.0, 0.0, 0.20), q_flu)

        ok_before = []
        over_white = []
        in_time_drop = []
        recovered = []

        # Trajectory:
        # t in [0.01..1.5]: x=0.5 (textured concrete -> healthy)
        # t in [1.5..3.0]:  x=4.0 (inside white-floor-box [1.8,8.8] -> NaN -> BellyVel None)
        # t in [3.0..4.0]:  x=0.5 (back on textured concrete -> recovers)
        # t in [4.0..5.0]:  x=0.5 (inside dropout window 4.0-5.0 -> BellyVel None)
        # t in [5.0..6.5]:  x=0.5 (after dropout -> recovers)
        for i in range(1, 660):
            t = i * 0.01
            px = 4.0 if (1.5 <= t < 3.0) else 0.5
            bv.on_att(t, q_ned)
            bv.on_gyro(t, 0.0, 0.0, 0.0)
            bv.on_lpos(t, 0.0, 0.0, 0.0, h_true, True)
            sim.on_truth(t, (px, 0.0, h_true + 0.12), q_flu, hagl=h_true)
            for pkt in sim.pop_due(t):
                bv.on_frame(pkt)
            if i % 10 == 0:
                res = bv.velocity(t)
                if 0.6 <= t <= 1.3:
                    ok_before.append(res is not None)
                elif 2.0 <= t <= 2.9:
                    over_white.append(res is None)
                elif 4.4 <= t <= 4.9:
                    in_time_drop.append(res is None)
                elif 5.5 <= t <= 6.4:
                    recovered.append(res is not None)

        self.assertTrue(all(ok_before), "Expected healthy belly_vel before white patch")
        self.assertTrue(all(over_white), "Expected BellyVel gated to None over white floor box")
        self.assertTrue(all(in_time_drop), "Expected BellyVel gated to None during time dropout")
        self.assertTrue(all(recovered), "Expected BellyVel recovery after dropout")

    def test_weak_nin_mode_also_gates_belly_vel(self):
        """Setting --weak-nin 12 (< min_nin=25) also gates BellyVel.velocity() to None."""
        sim = sbf.BellyFlowSim(
            calib_path=CALIB_PATH, rate_hz=15.0, latency_ms=60.0, noise_px=0.0, seed=3,
            white_floor_boxes=sbf.parse_boxes("1.8,8.8,-3.2,3.2"), weak_nin=12,
        )
        bv = BellyVel(CALIB_PATH, lat_s=0.06, gate=1.0)
        q_ned = quat_from_rpy_wxyz(0.0, 0.0, math.pi * 0.5)
        q_flu = (0.0, 0.0, 0.0, 1.0)
        sim.on_truth(0.0, (0.0, 0.0, 0.20), q_flu)
        gated = []
        for i in range(1, 150):
            t = i * 0.01
            bv.on_att(t, q_ned)
            bv.on_gyro(t, 0.0, 0.0, 0.0)
            bv.on_lpos(t, 0.0, 0.0, 0.0, 1.5, True)
            sim.on_truth(t, (4.0, 0.0, 1.62), q_flu, hagl=1.5)
            for pkt in sim.pop_due(t):
                self.assertEqual(pkt["nin"], 12)
                bv.on_frame(pkt)
            if i >= 60 and i % 10 == 0:
                gated.append(bv.velocity(t) is None)
        self.assertTrue(all(gated))
        self.assertEqual(bv.why, "tracking weak")

    def test_latency_queue_and_cli_parser(self):
        sim = sbf.BellyFlowSim(calib_path=CALIB_PATH, rate_hz=15.0, latency_ms=60.0, noise_px=0.0)
        sim.on_truth(0.0, (0.0, 0.0, 0.20), (0.0, 0.0, 0.0, 1.0))
        pkt = None
        for i in range(1, 10):
            pkt = sim.on_truth(i * 0.01, (0.0, 0.0, 1.62), (0.0, 0.0, 0.0, 1.0))
            if pkt is not None:
                t_cap = i * 0.01
                break
        self.assertIsNotNone(pkt)
        self.assertAlmostEqual(pkt["t"], t_cap + 0.060, places=5)
        self.assertEqual(sim.pop_due(t_cap + 0.030), [])
        due = sim.pop_due(t_cap + 0.061)
        self.assertEqual(len(due), 1)

        ap = sbf.build_arg_parser()
        a = ap.parse_args(["--port", "14671", "--rate", "15", "--rate-jitter-ms", "15",
                           "--latency-ms", "60", "--noise-px", "0.4", "--dropout", "20-26,47-53",
                           "--white-floor-box", "1.8,8.8,-3.2,3.2",
                           "--yaw-blink-prob", "0.26", "--yaw-rate-thresh", "0.25", "--yaw-blink-burst", "3",
                           "--yaw-spike-prob", "0.08", "--yaw-spike-mps", "1.6", "--sim-time"])
        self.assertEqual(a.port, 14671)
        self.assertAlmostEqual(a.rate_jitter_ms, 15.0)
        self.assertAlmostEqual(a.yaw_blink_prob, 0.26)
        self.assertAlmostEqual(a.yaw_rate_thresh, 0.25)
        self.assertEqual(a.yaw_blink_burst, 3)
        self.assertAlmostEqual(a.yaw_spike_prob, 0.08)
        self.assertAlmostEqual(a.yaw_spike_mps, 1.6)
        self.assertEqual(sbf.parse_windows(a.dropout), [(20.0, 26.0), (47.0, 53.0)])
        self.assertEqual(sbf.parse_boxes(a.white_floor_box), [(1.8, 8.8, -3.2, 3.2)])

    def test_flight7_rate_jitter_varies_dt_and_preserves_belly_vel_accuracy(self):
        """Flight #7: --rate-jitter-ms 15 produces genuine dt spread while keeping BellyVel RMSE < 0.08 m/s."""
        sim = sbf.BellyFlowSim(
            calib_path=CALIB_PATH, rate_hz=15.0, rate_jitter_ms=15.0, latency_ms=60.0, noise_px=0.4, seed=5,
        )
        bv = BellyVel(CALIB_PATH, lat_s=0.06, gate=1.0)
        q_ned = quat_from_rpy_wxyz(0.0, 0.0, math.pi * 0.5)
        q_flu = (0.0, 0.0, 0.0, 1.0)
        h_true = 1.50
        dt_odom = 0.005
        vf_cmd, vr_cmd = 0.60, -0.25
        px, py = 0.0, 0.0
        sim.on_truth(0.0, (0.0, 0.0, 0.20), q_flu)
        dts = []
        errs = []
        for i in range(1, 800):
            t = i * dt_odom
            px += vf_cmd * dt_odom
            py -= vr_cmd * dt_odom
            bv.on_att(t, q_ned)
            bv.on_gyro(t, 0.0, 0.0, 0.0)
            bv.on_lpos(t, -vr_cmd, vf_cmd, 0.0, h_true, True)
            pkt = sim.on_truth(t, (px, py, h_true + 0.12), q_flu, hagl=h_true)
            if pkt is not None:
                dts.append(pkt["dt"])
            for p in sim.pop_due(t):
                bv.on_frame(p)
            if i >= 120 and i % 10 == 0:
                res = bv.velocity(t)
                self.assertIsNotNone(res, "BellyVel returned None under rate jitter: %s" % bv.why)
                errs.append(math.hypot(res[0][0] - vf_cmd, res[0][1] - vr_cmd))
        self.assertGreater(len(dts), 40)
        self.assertGreater(float(np.std(dts)), 0.004, "Expected jittered pkt dt spread, got std=%.5f" % float(np.std(dts)))
        self.assertLess(min(dts), 0.060)
        self.assertGreater(max(dts), 0.074)
        rmse = math.sqrt(float(np.mean(np.square(errs))))
        self.assertLess(rmse, 0.08, "BellyVel RMSE under rate jitter too high: %.4f m/s" % rmse)

    def test_flight7_yaw_blink_prob_fires_only_above_thresh_and_gates_belly_vel(self):
        """Flight #7: --yaw-blink-prob 0.26 drops ~26% frames during |wz|>0.25 rad/s and causes BellyVel blinks."""
        sim = sbf.BellyFlowSim(
            calib_path=CALIB_PATH, rate_hz=15.0, latency_ms=60.0, noise_px=0.3, seed=19,
            yaw_blink_prob=0.26, yaw_rate_thresh=0.25, yaw_blink_burst=3,
        )
        bv = BellyVel(CALIB_PATH, lat_s=0.06, gate=1.0)
        h_true = 1.50
        dt_odom = 0.01
        sim.on_truth(0.0, (0.0, 0.0, 0.20), (0.0, 0.0, 0.0, 1.0))

        # Phase 1 (0..10 s): slow yaw |wz|=0.05 rad/s <= 0.25 -> zero blinks
        yaw_enu = 0.0
        slow_none = 0
        slow_ticks = 0
        for i in range(1, 1001):
            t = i * dt_odom
            wz = 0.05
            yaw_enu -= wz * dt_odom
            q_flu = _quat_flu_enu_from_rpy_frd(0.0, 0.0, yaw_enu)
            q_ned = quat_from_rpy_wxyz(0.0, 0.0, math.pi * 0.5 - yaw_enu)
            bv.on_att(t, q_ned)
            bv.on_gyro(t, 0.0, 0.0, wz)
            bv.on_lpos(t, 0.0, 0.0, 0.0, h_true, True)
            sim.on_truth(t, (0.0, 0.0, h_true + 0.12), q_flu, hagl=h_true)
            for p in sim.pop_due(t):
                bv.on_frame(p)
            if i >= 60 and i % 5 == 0:
                slow_ticks += 1
                if bv.velocity(t) is None:
                    slow_none += 1
        self.assertEqual(sim.n_yaw_blinks, 0)
        self.assertEqual(slow_none, 0)

        # Phase 2 (10..50 s): corridor_yaw_spin rate wz=0.324 rad/s > 0.25 -> ~26% NaN frames + BellyVel blinks
        emitted_before = sim.n_emitted
        spin_none = 0
        spin_ticks = 0
        for i in range(1001, 5001):
            t = i * dt_odom
            wz = 0.3243
            yaw_enu -= wz * dt_odom
            q_flu = _quat_flu_enu_from_rpy_frd(0.0, 0.0, yaw_enu)
            q_ned = quat_from_rpy_wxyz(0.0, 0.0, math.pi * 0.5 - yaw_enu)
            bv.on_att(t, q_ned)
            bv.on_gyro(t, 0.0, 0.0, wz)
            bv.on_lpos(t, 0.0, 0.0, 0.0, h_true, True)
            sim.on_truth(t, (0.0, 0.0, h_true + 0.12), q_flu, hagl=h_true)
            for p in sim.pop_due(t):
                bv.on_frame(p)
            if i >= 1060 and i % 5 == 0:
                spin_ticks += 1
                if bv.velocity(t) is None:
                    spin_none += 1

        spin_frames = sim.n_emitted - emitted_before
        raw_blink_frac = sim.n_yaw_blinks / float(spin_frames)
        bv_blink_frac = spin_none / float(spin_ticks)
        self.assertGreater(raw_blink_frac, 0.18, "Raw yaw blink fraction %.3f too low" % raw_blink_frac)
        self.assertLess(raw_blink_frac, 0.34, "Raw yaw blink fraction %.3f too high" % raw_blink_frac)
        self.assertGreater(bv_blink_frac, 0.12, "BellyVel blink fraction %.3f too low" % bv_blink_frac)
        self.assertLess(bv_blink_frac, 0.42, "BellyVel blink fraction %.3f too high" % bv_blink_frac)

    def test_flight7_yaw_spike_prob_injects_outliers_only_during_yaw_turns(self):
        """Flight #7: --yaw-spike-prob injects > 1.0 m/s outlier frames only when |wz| > thresh."""
        sim = sbf.BellyFlowSim(
            calib_path=CALIB_PATH, rate_hz=15.0, latency_ms=60.0, noise_px=0.0, seed=23,
            yaw_spike_prob=0.20, yaw_spike_mps=1.6, yaw_rate_thresh=0.25,
        )
        # Below threshold: zero spikes
        for k in range(100):
            pkt = sim.synthesize_packet(1.0 + k / 15.0, 1.0 / 15.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.10), 1.5)
            self.assertTrue(math.isfinite(pkt["dx"]))
        self.assertEqual(sim.n_yaw_spikes, 0)

        # Above threshold: ~20% spikes with recovered velocity > 1.0 m/s
        high_v = 0
        for k in range(250):
            gz = 0.35
            pkt = sim.synthesize_packet(10.0 + k / 15.0, 1.0 / 15.0, (0.0, 0.0, 0.0), (0.0, 0.0, gz), 1.5)
            dt_q = pkt["dt"]
            vcam = sim.Q.T.dot(np.array([pkt["dx"], pkt["dy"]])) / sim.k * 1.5 / dt_q
            v_rec = vcam - gz * sim.lever
            if float(np.linalg.norm(v_rec)) > 1.0:
                high_v += 1
        self.assertGreater(sim.n_yaw_spikes, 25)
        self.assertEqual(high_v, sim.n_yaw_spikes)

    def test_dynamic_tilt_and_noisy_belly_vel_accuracy(self):
        """Dynamic pitch/roll oscillation + noise_px=0.5 exercises Ag derotation and keeps RMSE < 0.08 m/s."""
        sim = sbf.BellyFlowSim(
            calib_path=CALIB_PATH, rate_hz=15.0, latency_ms=60.0, noise_px=0.5, seed=11,
        )
        bv = BellyVel(CALIB_PATH, lat_s=0.06, gate=1.0)
        h_true = 1.50
        dt_odom = 0.01
        sim.on_truth(0.0, (0.0, 0.0, 0.20), (0.0, 0.0, 0.0, 1.0))
        prev_R = sbf.rot_from_quat_xyzw(0.0, 0.0, 0.0, 1.0)
        px, py = 0.0, 0.0
        errs = []
        for i in range(1, 350):
            t = i * dt_odom
            roll = 0.14 * math.sin(2.5 * t)
            pitch = 0.12 * math.cos(2.0 * t)
            yaw_enu = 0.25 * math.sin(0.8 * t)
            q_flu = _quat_flu_enu_from_rpy_frd(roll, pitch, yaw_enu)
            R_ef = sbf.rot_from_quat_xyzw(*q_flu)
            dR = prev_R.T @ R_ef
            w_flu = sbf.rotvec_from_rot(dR) / dt_odom
            w_frd = np.array([w_flu[0], -w_flu[1], -w_flu[2]])
            prev_R = R_ef

            vf_t, vr_t = 0.55, -0.20
            v_enu = R_ef @ np.array([vf_t, -vr_t, 0.0])
            px += float(v_enu[0]) * dt_odom
            py += float(v_enu[1]) * dt_odom

            yaw_ned = math.pi * 0.5 - yaw_enu
            q_ned = quat_from_rpy_wxyz(roll, pitch, yaw_ned)
            R_ned = sbf.rot_from_quat_xyzw(q_ned[1], q_ned[2], q_ned[3], q_ned[0])
            v_ned = R_ned @ np.array([vf_t, vr_t, 0.0])

            bv.on_att(t, q_ned)
            bv.on_gyro(t, float(w_frd[0]), float(w_frd[1]), float(w_frd[2]))
            bv.on_lpos(t, float(v_ned[0]), float(v_ned[1]), float(v_ned[2]), h_true, True)
            sim.on_truth(t, (px, py, h_true + 0.12), q_flu, hagl=h_true)
            for pkt in sim.pop_due(t):
                bv.on_frame(pkt)
            if i >= 60 and i % 10 == 0:
                res = bv.velocity(t)
                self.assertIsNotNone(res, "BellyVel None under dynamic tilt: %s" % bv.why)
                errs.append(math.hypot(res[0][0] - vf_t, res[0][1] - vr_t))
        rmse = math.sqrt(float(np.mean(np.square(errs))))
        self.assertLess(rmse, 0.08, "Noisy dynamic-tilt BellyVel RMSE too high: %.4f m/s" % rmse)


class TestEvFaultInjectRealism(unittest.TestCase):
    def test_mode1_of_alias_px4_ekf2_sign_and_ramp(self):
        """Mode 1: verify exact PX4 EKF2.cpp:2562 + optical_flow_control.cpp:108,142-143 sign & ramp."""
        specs = efi.parse_of_alias("20-26:0.85:-0.15:102,47-53:0.95:0.0:110:0")
        self.assertEqual(len(specs), 2)
        self.assertIsNone(efi.compute_of_alias_vel(15.0, specs, (-0.80, 0.0)))

        # Mid-ramp at t=20.5 with default_ramp_s=1.0: half-way from -0.80 to +0.85 -> +0.025
        vx_mid, vy_mid, q_mid = efi.compute_of_alias_vel(20.5, specs, (-0.80, 0.0), default_ramp_s=1.0)
        self.assertAlmostEqual(vx_mid, 0.025, places=6)
        self.assertAlmostEqual(vy_mid, -0.075, places=6)
        self.assertEqual(q_mid, 102)

        # Full alias plateau at t=22.0: exact (+0.85, -0.15) opposing -0.80 m/s cruise
        vx_full, vy_full, q_full = efi.compute_of_alias_vel(22.0, specs, (-0.80, 0.0), default_ramp_s=1.0)
        self.assertAlmostEqual(vx_full, 0.85, places=6)
        self.assertAlmostEqual(vy_full, -0.15, places=6)
        self.assertGreaterEqual(q_full, 80)
        self.assertLessEqual(q_full, 115)

        # Second window has explicit ramp=0 -> instant step at t=47.0
        vx_s2, vy_s2, q_s2 = efi.compute_of_alias_vel(47.0, specs, (-0.80, 0.0), default_ramp_s=1.0)
        self.assertAlmostEqual(vx_s2, 0.95, places=6)
        self.assertAlmostEqual(vy_s2, 0.0, places=6)
        self.assertEqual(q_s2, 110)

        # Verify exact round-trip through PX4 EKF2.cpp:2562-2563 & optical_flow_control.cpp:108,142-143
        hagl = 1.50
        cos_tilt = math.cos(math.radians(8.0))
        dt = 0.02
        gyro = (0.12, -0.18, 0.05)
        sample = efi.build_of_sample(vx_full, vy_full, hagl, dt, q_full, gyro_frd=gyro, cos_tilt=cos_tilt, stamp_us=123456)
        # Replicate PX4 EKF2.cpp:2562-2563 + optical_flow_control.cpp:108,142-143 verbatim
        flow_dt = sample["integration_timespan_us"] * 1e-6
        flow_rate = np.array([-sample["pixel_flow"][0], -sample["pixel_flow"][1]]) / flow_dt
        gyro_rate = np.array([-sample["delta_angle"][0], -sample["delta_angle"][1]]) / flow_dt
        flow_comp = flow_rate - gyro_rate
        rng_m = hagl / cos_tilt
        ekf_vx_body = -flow_comp[1] * rng_m
        ekf_vy_body = +flow_comp[0] * rng_m
        self.assertAlmostEqual(ekf_vx_body, vx_full, places=5)
        self.assertAlmostEqual(ekf_vy_body, vy_full, places=5)
        # Also verify FC-gyro cancellation (EKF2_OF_GYR_SRC=1: _ref_body_rate = -gyro)
        flow_comp_fc = flow_rate - (-np.array([gyro[0], gyro[1]]))
        self.assertAlmostEqual(-flow_comp_fc[1] * rng_m, vx_full, places=5)
        self.assertAlmostEqual(+flow_comp_fc[0] * rng_m, vy_full, places=5)

        # Additive mode check (gentle EKF drift perturbation hook)
        add_specs = efi.parse_of_alias("10-30:0.04:-0.03:180:0")
        va_x, va_y, qa = efi.compute_of_alias_vel(15.0, add_specs, (0.10, -0.05), mode="add")
        self.assertAlmostEqual(va_x, 0.14, places=6)
        self.assertAlmostEqual(va_y, -0.08, places=6)
        self.assertEqual(qa, 180)

    def test_mode2_lidar_offset_relock_and_jitter_via_scan_loc_icp(self):
        """Mode 2: verify shift_scan_ranges produces exact ~0.40 m ICP relock & jitter gives ~5-7 cm ICP spread."""
        gmap = _build_room_gridmap()
        r_clean, ang_min, ang_inc = _raycast_room_scan(0.0, 0.0, 0.0)

        # 1. Exact +0.40 m East, -0.15 m North offset relock
        r_off = efi.shift_scan_ranges(r_clean, ang_min, ang_inc, 0.12, 8.0, 0.40, -0.15)
        L_off, _ = scan_loc.level_scan(r_off, ang_min, ang_inc, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.15, rmax=8.0, height=1.5)
        fix_off = scan_loc.icp(gmap, L_off, (0.35, -0.10, 0.0))
        self.assertIsNotNone(fix_off)
        self.assertEqual(fix_off["rank"], 3)
        self.assertGreater(fix_off["inl"], 0.88)
        self.assertAlmostEqual(fix_off["pose"][0], 0.40, delta=0.05)
        self.assertAlmostEqual(fix_off["pose"][1], -0.15, delta=0.05)

        # 2. Per-scan jitter = 0.06 m -> ICP poses genuinely jitter ~5-7 cm RMS while staying rank=3
        rng = np.random.default_rng(42)
        poses = []
        for _ in range(30):
            r_jit, _ = efi.apply_lidar_jitter(r_clean, ang_min, ang_inc, 0.12, 8.0, 0.06, rng)
            L_j, _ = scan_loc.level_scan(r_jit, ang_min, ang_inc, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.15, rmax=8.0, height=1.5)
            fx = scan_loc.icp(gmap, L_j, (0.0, 0.0, 0.0))
            self.assertIsNotNone(fx)
            self.assertEqual(fx["rank"], 3)
            self.assertGreater(fx["inl"], 0.85)
            poses.append((fx["pose"][0], fx["pose"][1]))
        arr = np.asarray(poses)
        rms_xy = float(np.sqrt(np.mean(arr[:, 0] ** 2 + arr[:, 1] ** 2)))
        std_axis = float(0.5 * (np.std(arr[:, 0]) + np.std(arr[:, 1])))
        self.assertGreater(std_axis, 0.035, "Jitter too small to test hover_calm: std=%.4f m" % std_axis)
        self.assertLess(std_axis, 0.10, "Jitter too large: std=%.4f m" % std_axis)
        self.assertGreater(rms_xy, 0.05)

        # Parser check
        rel = efi.parse_lidar_offset_relocks("20:0.40:0.0,55:-0.25:0.30:3.0")
        self.assertEqual(rel, [(20.0, 0.40, 0.0, 2.5), (55.0, -0.25, 0.30, 3.0)])

    def test_mode2_radial_jitter_clamp_matches_log26_hover(self):
        """Mode 2 (#121): radial 2.5*sigma jitter clamp at sigma=0.020 m keeps steps < 0.12 m hover_jump."""
        rng = np.random.default_rng(7)
        sig = 0.020
        pts = np.array([efi.sample_lidar_jitter(sig, rng) for _ in range(1000)])
        r2d = np.hypot(pts[:, 0], pts[:, 1])
        steps = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        self.assertLessEqual(float(np.max(r2d)), 2.5 * sig + 1e-9)
        self.assertLess(float(np.max(steps)), 0.12, "Scan-to-scan jitter exceeded 0.12 m hover_jump threshold")
        self.assertGreater(float(np.percentile(steps, 95)), 0.045)
        self.assertLess(float(np.percentile(steps, 95)), 0.085)

    def test_mode3_lidar_clutter_inlier_fraction_via_scan_loc_icp(self):
        """Mode 3: 28-32 % dynamic unmapped clutter produces ICP inl in [0.52, 0.74] with rank=3."""
        gmap = _build_room_gridmap()
        r_clean, ang_min, ang_inc = _raycast_room_scan(0.0, 0.0, 0.0)
        rng = np.random.default_rng(7)
        inls = []
        for _ in range(15):
            r_cl = efi.apply_lidar_clutter(r_clean, 0.12, 8.0, 0.32, rng)
            L_c, _ = scan_loc.level_scan(r_cl, ang_min, ang_inc, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.15, rmax=8.0, height=1.5)
            fx = scan_loc.icp(gmap, L_c, (0.0, 0.0, 0.0))
            self.assertIsNotNone(fx)
            self.assertEqual(fx["rank"], 3)
            inls.append(float(fx["inl"]))
        mean_inl = float(np.mean(inls))
        self.assertGreaterEqual(mean_inl, 0.52, "mean inl=%.3f below 0.52" % mean_inl)
        self.assertLessEqual(mean_inl, 0.74, "mean inl=%.3f above 0.74" % mean_inl)
        self.assertEqual(efi.parse_lidar_clutter("10-50:0.28"), [(10.0, 50.0, 0.28)])

    def test_mode5_points_drop_4_to_8s_and_vio_freeze_parsers(self):
        """Mode 5: verify 4-8 s --points-drop and --vio-freeze windows parse and evaluate cleanly."""
        ap = efi.build_arg_parser()
        a = ap.parse_args(["--points-drop", "15-21,35-42.5", "--vio-freeze", "16-20"])
        p_wins = efi.parse_windows(a.points_drop)
        f_wins = efi.parse_windows(a.vio_freeze)
        self.assertEqual(p_wins, [(15.0, 21.0), (35.0, 42.5)])
        self.assertEqual(f_wins, [(16.0, 20.0)])
        self.assertTrue(efi.in_any(18.0, p_wins))
        self.assertTrue(efi.in_any(40.0, p_wins))
        self.assertFalse(efi.in_any(25.0, p_wins))
        self.assertTrue(efi.in_any(18.0, f_wins))
        self.assertFalse(efi.in_any(20.5, f_wins))

    def test_mode6_vio_delay_queue_lag_jitter_and_fifo_order(self):
        """Mode 6: DelayQueue delays messages by 160 +- 30 ms, preserves original stamps & FIFO order."""
        q = efi.DelayQueue(delay_ms=160.0, jitter_ms=30.0, rng=np.random.default_rng(99))
        self.assertTrue(q.active)
        lags = []
        delivered_seqs = []
        prev_due = -1.0
        # Enqueue 100 poses at 15 Hz (dt = 66.7 ms), original stamp = enqueue_t
        for seq in range(100):
            t_enq = 10.0 + seq / 15.0
            due = q.push(t_enq, {"seq": seq, "stamp": t_enq})
            self.assertGreaterEqual(due, prev_due, "DelayQueue broke FIFO monotonicity")
            prev_due = due
            lags.append((due - t_enq) * 1e3)
        # Drain at 100 Hz
        for step in range(1000, 1800):
            t_now = step * 0.01
            for item in q.pop_due(t_now):
                delivered_seqs.append(item["seq"])
                obs_lag_ms = (t_now - item["stamp"]) * 1e3
                self.assertGreaterEqual(obs_lag_ms, 129.0)
                self.assertLessEqual(obs_lag_ms, 205.0)
        self.assertEqual(delivered_seqs, list(range(100)))
        mean_lag = float(np.mean(lags))
        self.assertGreater(mean_lag, 145.0)
        self.assertLess(mean_lag, 175.0)
        self.assertGreater(float(np.std(lags)), 10.0)

    def test_existing_cli_backward_compatibility(self):
        """Existing s1..s5 suite flags still parse identically with new realism defaults disabled."""
        ap = efi.build_arg_parser()
        a = ap.parse_args([
            "--seed", "1", "--drift", "0.03 8.0 0.07", "--vio-drop", "15-35", "--drop-points",
            "--vio-yaw-jumps", "50:25", "--vio-yaw-ramps", "65-75:2.0",
            "--vio-jumps", "45:1.0:0,82:1.5:120", "--corridor", "52-80",
            "--corridor-mode", "world-room", "--lidar-drop", "28-36,88-96",
        ])
        self.assertEqual(a.of_alias, "")
        self.assertEqual(a.lidar_jitter_m, 0.0)
        self.assertEqual(a.lidar_offset_relock, "")
        self.assertEqual(a.lidar_clutter, "")
        self.assertEqual(a.vio_freeze, "")
        self.assertEqual(a.vio_delay_ms, 0.0)
        self.assertEqual(a.vio_delay_jitter_ms, 0.0)
        self.assertEqual(a.bystander_walk, "")

    def test_flight7_bystander_walk_rear_arc_sweep_and_icp(self):
        """Flight #7 (log27): --bystander-walk sweeps 2.06 -> 8.01 m over 180 +- 20 deg behind drone."""
        specs = efi.parse_bystander_walks("31-35:2.06:8.01:180:20")
        self.assertEqual(len(specs), 1)
        a_b, b_b, r0, r1, c_rad, h_rad = specs[0]
        self.assertEqual((a_b, b_b), (31.0, 35.0))
        self.assertAlmostEqual(r0, 2.06, places=4)
        self.assertAlmostEqual(r1, 8.01, places=4)
        self.assertAlmostEqual(math.degrees(c_rad), 180.0, places=4)
        self.assertAlmostEqual(math.degrees(h_rad), 20.0, places=4)

        gmap = _build_room_gridmap()
        r_clean, ang_min, ang_inc = _raycast_room_scan(0.0, 0.0, 0.0)
        ang = ang_min + ang_inc * np.arange(len(r_clean))
        da_rear = np.abs((ang - math.pi + math.pi) % (2.0 * math.pi) - math.pi)
        rear_mask = da_rear <= math.radians(20.0)
        fwd_mask = np.abs(ang) <= math.radians(20.0)

        # Inactive outside [31, 35]
        r_pre, act_pre = efi.apply_bystander_walk(r_clean, ang_min, ang_inc, 0.12, 8.0, 30.5, specs)
        self.assertFalse(act_pre)
        np.testing.assert_array_equal(r_pre, r_clean)
        r_post, act_post = efi.apply_bystander_walk(r_clean, ang_min, ang_inc, 0.12, 8.0, 35.5, specs)
        self.assertFalse(act_post)
        np.testing.assert_array_equal(r_post, r_clean)

        # At t=31.0 s: rear sector occluded at ~2.06..2.14 m, forward sector untouched
        r_t0, act0 = efi.apply_bystander_walk(r_clean, ang_min, ang_inc, 0.12, 8.0, 31.0, specs, rng=np.random.default_rng(1))
        self.assertTrue(act0)
        np.testing.assert_array_equal(r_t0[fwd_mask], r_clean[fwd_mask])
        self.assertTrue(np.all(r_t0[rear_mask] < 2.25))
        self.assertTrue(np.all(r_t0[rear_mask] > 1.95))

        # At midpoint t=33.0 s: rear center beam ~5.035 m (linear sweep 2.06 -> 8.01 m)
        r_mid, act_mid = efi.apply_bystander_walk(r_clean, ang_min, ang_inc, 0.12, 8.0, 33.0, specs, rng=None)
        self.assertTrue(act_mid)
        rear_center_idx = int(np.argmin(da_rear))
        self.assertAlmostEqual(float(r_mid[rear_center_idx]), 0.5 * (2.06 + 8.01), delta=0.05)

        # Physical occlusion: bystander at 8.01 m (t=35.0 s) must NOT overwrite closer 6.0 m rear wall
        r_far, act_far = efi.apply_bystander_walk(r_clean, ang_min, ang_inc, 0.12, 8.5, 35.0, specs, rng=None)
        self.assertTrue(act_far)
        np.testing.assert_array_equal(r_far[rear_mask], r_clean[rear_mask])

        # Open rear corridor (inf ranges behind drone): bystander occludes inf at t=34.5 s (~7.27 m)
        r_open = np.full(len(r_clean), np.inf, dtype=float)
        r_open_b, act_open = efi.apply_bystander_walk(r_open, ang_min, ang_inc, 0.12, 8.5, 34.5, specs, rng=None)
        self.assertTrue(act_open)
        self.assertTrue(np.all(np.isfinite(r_open_b[rear_mask])))
        self.assertAlmostEqual(float(r_open_b[rear_center_idx]), 2.06 + (3.5 / 4.0) * (8.01 - 2.06), delta=0.05)
        self.assertTrue(np.all(np.isinf(r_open_b[fwd_mask])))

        # ICP remains locked (rank=3) while reflecting the ~40 deg occluded rear sector (~11% beams)
        L_c, _ = scan_loc.level_scan(r_clean, ang_min, ang_inc, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.15, rmax=8.0, height=1.5)
        L_b, _ = scan_loc.level_scan(r_t0, ang_min, ang_inc, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.15, rmax=8.0, height=1.5)
        fx_c = scan_loc.icp(gmap, L_c, (0.0, 0.0, 0.0))
        fx_b = scan_loc.icp(gmap, L_b, (0.0, 0.0, 0.0))
        self.assertIsNotNone(fx_b)
        self.assertEqual(fx_b["rank"], 3)
        self.assertLess(fx_b["inl"], fx_c["inl"] - 0.06)

        # CLI flag check
        a = efi.build_arg_parser().parse_args(["--bystander-walk", "31-35:2.06:8.01:180:20"])
        self.assertEqual(a.bystander_walk, "31-35:2.06:8.01:180:20")


class TestSupervisorFlightRealism(unittest.TestCase):
    def test_scurve_leg_analytical_kinematics(self):
        """SCurveLeg satisfies numerical ds/dt == v and dv/dt == a to < 1e-3 across all phases."""
        leg = sf.SCurveLeg(2.0, (0.0, 0.0), (0.0, 5.6), v_max=1.8, a_max=2.2, t_jerk=0.15)
        self.assertAlmostEqual(leg.a_eff, 2.2, places=6)
        self.assertAlmostEqual(leg.v_peak, 1.8, places=6)
        dt = 0.002
        ts = np.arange(leg.t0, leg.t1 + 0.001, dt)
        s_vals, v_vals, a_vals = [], [], []
        for t in ts:
            s, v, a = leg.eval_1d(t)
            s_vals.append(s)
            v_vals.append(v)
            a_vals.append(a)
        s_arr = np.asarray(s_vals)
        v_arr = np.asarray(v_vals)
        a_arr = np.asarray(a_vals)
        self.assertAlmostEqual(s_arr[0], 0.0, places=6)
        self.assertAlmostEqual(s_arr[-1], 5.6, places=5)
        self.assertAlmostEqual(v_arr[0], 0.0, places=6)
        self.assertAlmostEqual(v_arr[-1], 0.0, places=5)
        ds_err = np.max(np.abs(np.diff(s_arr) / dt - 0.5 * (v_arr[:-1] + v_arr[1:])))
        dv_err = np.max(np.abs(np.diff(v_arr) / dt - 0.5 * (a_arr[:-1] + a_arr[1:])))
        self.assertLess(ds_err, 1e-3)
        self.assertLess(dv_err, 5e-3)

    def test_mode1_cruise_alias_profile_hits_minus_0p8_over_white_floor(self):
        """Mode 1 (cruise_alias): backward -0.80 m/s cruise crosses ENU white patch [1.8, 8.8] cleanly."""
        traj = sf.build_profile_trajectory("cruise_alias", duration_s=60.0)
        self.assertIsNotNone(traj)
        white_back_ticks = 0
        min_ve = 0.0
        for step in range(0, 600):
            t = step * 0.1
            (dn, de), (vn, ve), _ = traj.sample(t)
            self.assertAlmostEqual(dn, 0.0, places=6)
            self.assertGreaterEqual(de, -0.05)
            self.assertLessEqual(de, 7.55)
            min_ve = min(min_ve, ve)
            # Inside white floor box x_enu=dE in [1.8, 8.8] while cruising backward at -0.80 m/s
            if 1.8 <= de <= 8.8 and ve <= -0.78:
                white_back_ticks += 1
        self.assertAlmostEqual(min_ve, -0.80, places=2)
        # Expect >= 10 s total (two ~6.5 s passes) of steady -0.80 m/s directly over white patch
        self.assertGreaterEqual(white_back_ticks, 100, "Only %.1f s at -0.8 m/s over white patch" % (white_back_ticks * 0.1))

    def test_mode2_posctl_hover_centered_rc_rate_and_supervisor_hover_calm(self):
        """Mode 2 (posctl_hover): >= 10 Hz centred sticks + nav_state=2 -> PositionSupervisor hover == 1."""
        self.assertGreaterEqual(sf.RATE_HZ, 10.0)
        rc = sf.build_centered_manual_control(1_000_000)
        self.assertTrue(rc["valid"])
        self.assertEqual(rc["data_source"], 2)  # SOURCE_MAVLINK_0 for COM_RC_IN_MODE=1
        self.assertEqual(rc["roll"], 0.0)
        self.assertEqual(rc["pitch"], 0.0)
        self.assertEqual(rc["yaw"], 0.0)
        self.assertEqual(rc["throttle"], 0.0)
        self.assertFalse(rc["sticks_moving"])

        # Feed directly into PositionSupervisor with auto_nav=False (nav_state=2 POSCTL)
        sup = PositionSupervisor(allow_vio=False, allow_lidar=True)
        sup.auto_nav = False  # nav_state == 2 (POSCTL) is NOT in (3, 5, 14)
        q_level = quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        hover_ones = 0
        for i in range(1, 100):
            t = i * (1.0 / sf.RATE_HZ)  # 20 Hz >= 10 Hz
            rc_msg = sf.build_centered_manual_control(int(t * 1e6))
            sup.on_ekf_att(t, q_level)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.5, 0.01, -0.01, 0.0, hagl=1.5, hagl_valid=True, xy_valid=True)
            sup.on_rc(t, rc_msg["roll"], rc_msg["pitch"], rc_msg["yaw"], rc_msg["throttle"])
            if i % 2 == 0:
                sup.on_lidar_fix(t, (0.0, 0.0, 0.0), rank=3, inl=0.92, n_pts=120, now=t)
            if i % 3 == 0:
                out = sup.step(t)
                if out is not None and out["hover_hold"]:
                    hover_ones += 1
        self.assertTrue(sup.sticks_centred)
        self.assertGreater(hover_ones, 10, "PositionSupervisor never entered hover_hold under posctl_hover sticks")

    def test_mode2_offset_relock_corr_m_and_jitter_under_hover_calm(self):
        """Mode 2 end-to-end: 0.40 m offset relock + 0.06 m scan jitter -> corr_m ~ 0.40 m drains cleanly."""
        gmap = _build_room_gridmap()
        r_clean, ang_min, ang_inc = _raycast_room_scan(0.0, 0.0, 0.0)
        sup = PositionSupervisor(allow_vio=False, allow_lidar=True)
        sup.auto_nav = False
        q_level = quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        rng = np.random.default_rng(123)

        corr_after_relock = None
        corr_end = None
        # Phase 1 (0..3 s): initial lock at (0,0)
        # Phase 2 (3..5.6 s): lidar drop (2.6 s > lidar_relock_gap_s=2.0 s)
        # Phase 3 (5.6..20 s): +0.40 m offset relock + 0.06 m jitter under POSCTL hover_calm
        for step in range(1, 201):
            t = step * 0.1
            sup.on_ekf_att(t, q_level)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True, xy_valid=True)
            rc_msg = sf.build_centered_manual_control(int(t * 1e6))
            sup.on_rc(t, rc_msg["roll"], rc_msg["pitch"], rc_msg["yaw"], rc_msg["throttle"])
            if t < 3.0:
                L, _ = scan_loc.level_scan(r_clean, ang_min, ang_inc, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.15, rmax=8.0, height=1.5)
                fx = scan_loc.icp(gmap, L, (0.0, 0.0, 0.0))
                sup.on_lidar_fix(t, fx["pose"], fx["rank"], fx["inl"], fx["n"], now=t)
            elif t >= 5.6:
                jx, jy = rng.normal(0.0, 0.06, 2)
                jx = float(max(-0.18, min(0.18, jx)))
                jy = float(max(-0.18, min(0.18, jy)))
                r_mod = efi.shift_scan_ranges(r_clean, ang_min, ang_inc, 0.12, 8.0, 0.40 + jx, jy)
                L, _ = scan_loc.level_scan(r_mod, ang_min, ang_inc, 0.0, 0.0, (0.0, 0.0, 0.23), rmin=0.15, rmax=8.0, height=1.5)
                fx = scan_loc.icp(gmap, L, (0.40, 0.0, 0.0))
                if fx is not None:
                    sup.on_lidar_fix(t, fx["pose"], fx["rank"], fx["inl"], fx["n"], now=t)
            out = sup.step(t)
            if out is not None and t >= 5.8 and out["source"] == "lidar":
                if corr_after_relock is None:
                    corr_after_relock = out["corr_m"]
                corr_end = out["corr_m"]

        self.assertIsNotNone(corr_after_relock, "Lidar did not relock after 0.40 m offset")
        self.assertGreater(corr_after_relock, 0.28, "Expected corr_m ~ 0.40 m on relock, got %.3f" % corr_after_relock)
        self.assertLess(corr_after_relock, 0.55)
        # Under hover_calm (v_corr_hover=0.01 m/s over ~14 s), corr_m must drain rather than grow
        self.assertLess(corr_end, corr_after_relock - 0.05,
                        "corr_m failed to drain under 0.06 m jitter: start=%.3f end=%.3f" % (corr_after_relock, corr_end))

    def test_mode4_multizone_excursion_gt_10m_within_automap_speed_gate(self):
        """Mode 4 (multizone_excursion): reaches 18.0 m (> 10 m), outbound <= 0.36 m/s for AutoMap frontier growth."""
        traj = sf.build_profile_trajectory("multizone_excursion", duration_s=120.0)
        self.assertIsNotNone(traj)
        max_dist = 0.0
        max_out_spd = 0.0
        max_spd = 0.0
        end_pos = (0.0, 0.0)
        for step in range(0, 1200):
            t = step * 0.1
            (dn, de), (vn, ve), _ = traj.sample(t)
            self.assertAlmostEqual(dn, 0.0, places=5)
            spd = math.hypot(vn, ve)
            max_dist = max(max_dist, math.hypot(dn, de))
            max_spd = max(max_spd, spd)
            if ve > 0.0:
                max_out_spd = max(max_out_spd, spd)
            end_pos = (dn, de)
        self.assertGreaterEqual(max_dist, 17.9, "Excursion %.2f m < 18 m" % max_dist)
        self.assertLessEqual(max_out_spd, 0.36, "Outbound speed %.2f m/s outruns AutoMap 8 s extend timer" % max_out_spd)
        self.assertLessEqual(max_spd, 0.75, "Speed %.2f m/s exceeds AutoMap 0.8 m/s gate" % max_spd)
        self.assertLess(math.hypot(*end_pos), 0.05, "Expected return to home before landing")

    def test_mode6_stop_go_accel_hits_1p5_to_2p5_mps2_both_axes(self):
        """Mode 6 (stop_go_accel): alternating 1.5-2.5 m/s^2 bursts on both E/W and N/S inside safe box."""
        traj = sf.build_profile_trajectory("stop_go_accel", duration_s=65.0)
        self.assertIsNotNone(traj)
        max_ae = 0.0
        min_ae = 0.0
        max_an = 0.0
        min_an = 0.0
        high_accel_s = 0.0
        for step in range(0, 650):
            t = step * 0.1
            (dn, de), (_vn, _ve), (an, ae) = traj.sample(t)
            # Obstacle-free safety box in indoor & indoor_white_floor
            self.assertLessEqual(abs(de), 2.85)
            self.assertLessEqual(abs(dn), 2.25)
            max_ae = max(max_ae, ae)
            min_ae = min(min_ae, ae)
            max_an = max(max_an, an)
            min_an = min(min_an, an)
            if math.hypot(an, ae) >= 1.5:
                high_accel_s += 0.1
        self.assertGreaterEqual(max_ae, 2.0)
        self.assertLessEqual(max_ae, 2.5)
        self.assertLessEqual(min_ae, -2.0)
        self.assertGreaterEqual(max_an, 1.8)
        self.assertLessEqual(min_an, -1.8)
        # Significant cumulative time spent at >= 1.5 m/s^2 to strongly excite EV_vel lag
        self.assertGreaterEqual(high_accel_s, 10.0)

    def test_flight7_corridor_yaw_spin_trajectory_and_yaw_schedule(self):
        """Flight #7 (log27): corridor_yaw_spin spins +353 deg in pure rank=2 core, cruises rank=2, returns rank=3."""
        traj = sf.build_profile_trajectory("corridor_yaw_spin", duration_s=95.0, spin_e=16.0)
        self.assertIsNotNone(traj)
        spin_t0, spin_t1 = traj.meta["spin_window"]
        self.assertAlmostEqual(spin_t1 - spin_t0, 19.0, places=4)
        self.assertGreater(spin_t0, 20.0)
        self.assertLess(spin_t1, 52.0)

        yaw_specs = sf.default_yaw_turns("corridor_yaw_spin", traj)
        self.assertEqual(len(yaw_specs), 1)
        yw_t0, yw_t1, yw_rad = yaw_specs[0]
        self.assertAlmostEqual(yw_t0, spin_t0, places=5)
        self.assertAlmostEqual(yw_t1, spin_t1, places=5)
        self.assertAlmostEqual(math.degrees(yw_rad), 353.0, places=3)
        # Constant yaw rate during spin must exceed belly_flow yaw-blink threshold (0.25 rad/s)
        spin_wz = yw_rad / (yw_t1 - yw_t0)
        self.assertGreater(spin_wz, 0.30)
        self.assertLess(spin_wz, 0.36)

        # Stationary throughout spin inside pure rank=2 core [15.0, 22.0]
        for u in np.linspace(0.0, 1.0, 40):
            t = spin_t0 + u * (spin_t1 - spin_t0)
            (dn, de), (vn, ve), (an, ae) = traj.sample(t)
            self.assertAlmostEqual(dn, 0.0, places=6)
            self.assertAlmostEqual(de, 16.0, places=4)
            self.assertAlmostEqual(math.hypot(vn, ve), 0.0, places=6)
            self.assertAlmostEqual(math.hypot(an, ae), 0.0, places=6)
        # Wrapped yaw after +353 deg from yaw0=0.0 is -7 deg
        self.assertAlmostEqual(math.degrees(sf.eval_yaw_turns(spin_t1 + 0.1, 0.0, yaw_specs)), -7.0, places=3)

        # Post-spin corridor-slide cruise stays inside verified rank=2 band [12.0, 24.0] and reaches 22 & 13 m,
        # then returns into Section A rank=3 (<= 7.0 m) before t=95 s.
        max_de_slide = 0.0
        min_de_slide = 1e9
        for step in range(int(spin_t1 * 10), 745):
            t = step * 0.1
            (dn, de), _, _ = traj.sample(t)
            self.assertAlmostEqual(dn, 0.0, places=6)
            self.assertGreaterEqual(de, 12.0)
            self.assertLessEqual(de, 24.0)
            max_de_slide = max(max_de_slide, de)
            min_de_slide = min(min_de_slide, de)
        self.assertGreaterEqual(max_de_slide, 21.9)
        self.assertLessEqual(min_de_slide, 13.1)
        (dn_end, de_end), (vn_end, ve_end), _ = traj.sample(92.0)
        self.assertAlmostEqual(dn_end, 0.0, places=6)
        self.assertLessEqual(de_end, 5.1)
        self.assertAlmostEqual(math.hypot(vn_end, ve_end), 0.0, places=6)

        # Custom --spin-e 18.0 keeps spin strictly stationary at 18.0 m
        traj18 = sf.build_profile_trajectory("corridor_yaw_spin", duration_s=95.0, spin_e=18.0)
        s0_18, s1_18 = traj18.meta["spin_window"]
        (_, de_mid18), (vn18, ve18), _ = traj18.sample(0.5 * (s0_18 + s1_18))
        self.assertAlmostEqual(de_mid18, 18.0, places=4)
        self.assertAlmostEqual(math.hypot(vn18, ve18), 0.0, places=6)

    def test_flight7_alt_mode_override_tracker_happy_and_failure_paths(self):
        """Flight #7 (log27): alt_mode_override verifies POSCTL -> 5.6 s ALTCTL (SA down) -> POSCTL."""
        self.assertEqual(sf.parse_window_pair("18.0-23.6"), (18.0, 23.6))
        with self.assertRaises(ValueError):
            sf.parse_window_pair("23.6-18.0")

        # Happy path: 20 Hz ticks over 50 s with 0.20 s PX4 mode-switch latency
        tr = sf.AltModeOverrideTracker(t_start=18.0, t_end=23.6, grace_s=3.0)
        dt = 1.0 / sf.RATE_HZ
        nav_state = sf.NAV_STATE_POSCTL
        pending_mode = None
        pending_at = None
        cmds = []
        for k in range(int(50.0 * sf.RATE_HZ) + 1):
            t = k * dt
            if pending_mode is not None and t >= pending_at:
                nav_state = sf.NAV_STATE_ALTCTL if pending_mode == sf.PX4_MAIN_MODE_ALTCTL else sf.NAV_STATE_POSCTL
                pending_mode = None
            cmd, err = tr.step(t, nav_state, dt)
            self.assertIsNone(err, "Unexpected error at t=%.2f: %s" % (t, err))
            if cmd is not None and pending_mode is None:
                cmds.append((round(t, 2), cmd))
                pending_mode = cmd
                pending_at = t + 0.20
        ok, msg = tr.validate_complete()
        self.assertTrue(ok, msg)
        self.assertGreaterEqual(tr.altctl_time_s, 5.2)
        self.assertLessEqual(tr.altctl_time_s, 5.8)
        self.assertGreaterEqual(tr.post_posctl_time_s, 25.0)
        self.assertEqual(cmds[0][1], sf.PX4_MAIN_MODE_ALTCTL)
        self.assertEqual(cmds[-1][1], sf.PX4_MAIN_MODE_POSCTL)

        # Failure path 1: PX4 never enters ALTCTL -> fails cleanly after grace_s
        tr_fail1 = sf.AltModeOverrideTracker(t_start=18.0, t_end=23.6, grace_s=2.0)
        err1 = None
        for k in range(int(22.0 * sf.RATE_HZ)):
            _, err = tr_fail1.step(k * dt, sf.NAV_STATE_POSCTL, dt)
            if err is not None:
                err1 = err
                break
        self.assertIsNotNone(err1)
        self.assertIn("failed to enter ALTCTL", err1)

        # Failure path 2: unexpected drop out of ALTCTL early (e.g. AUTO_LAND=18)
        tr_fail2 = sf.AltModeOverrideTracker(t_start=18.0, t_end=23.6)
        tr_fail2.step(18.0, sf.NAV_STATE_POSCTL, dt)
        tr_fail2.step(18.1, sf.NAV_STATE_ALTCTL, dt)
        _, err2 = tr_fail2.step(20.0, 18, dt)
        self.assertIsNotNone(err2)
        self.assertIn("left ALTCTL early", err2)

        # Failure path 3: PX4 fails to return to POSCTL after t_end
        tr_fail3 = sf.AltModeOverrideTracker(t_start=18.0, t_end=23.6, grace_s=2.0)
        tr_fail3.step(18.0, sf.NAV_STATE_POSCTL, dt)
        tr_fail3.step(18.1, sf.NAV_STATE_ALTCTL, dt)
        tr_fail3.step(23.6, sf.NAV_STATE_ALTCTL, dt)
        _, err3 = tr_fail3.step(26.0, sf.NAV_STATE_ALTCTL, dt)
        self.assertIsNotNone(err3)
        self.assertIn("failed to return to POSCTL", err3)
        ok_inc, _ = tr_fail3.validate_complete()
        self.assertFalse(ok_inc)

    def test_cli_backward_compatibility_and_new_profiles(self):
        ap = sf.build_arg_parser()
        for prof in ("faults", "hover3m", "cruise_alias", "posctl_hover", "multizone_excursion",
                     "stop_go_accel", "corridor_yaw_spin", "alt_mode_override"):
            a = ap.parse_args(["--profile", prof, "--alt", "1.5", "--sim-time"])
            self.assertEqual(a.profile, prof)
        a_f7 = ap.parse_args(["--profile", "corridor_yaw_spin", "--spin-e", "17.5",
                              "--alt-override-window", "15.0-20.6"])
        self.assertAlmostEqual(a_f7.spin_e, 17.5)
        self.assertEqual(a_f7.alt_override_window, "15.0-20.6")
        a_old = ap.parse_args(["--profile", "faults", "--duration", "125",
                               "--wind", "15-45:1.5:45", "--gusts", "68-100:0.9-2.2:1.5"])
        self.assertEqual(a_old.duration, 125.0)
        self.assertEqual(sf.parse_wind(a_old.wind), [(15.0, 45.0, 1.5, 45.0)])
        self.assertEqual(len(sf.parse_gusts(a_old.gusts)), 1)


if __name__ == "__main__":
    unittest.main()
