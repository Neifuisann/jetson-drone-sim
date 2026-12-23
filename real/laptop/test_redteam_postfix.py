#!/usr/bin/env python3
"""Post-fix Red-Team & Cross-Module Integration Challenger suite (Wave 2, Track 3).

Attacks cross-module seams and newly landed Wave 1 / Flight #7 fixes across:
  1. Coupled BellyVel.velocity() + pos_supervisor.filter_belly_vel() double-hold chaining
     & safety-gate bypasses (blank white floor, crash spin, kill-switch flag, EKF disagree, height).
  2. Corridor-slide guard false positives (lidar_prior_err_cap=0.45 m relock-drop thrash,
     slide_rej dropping strong static-wall rank-3 lock under gradual EKF drift) + AutoMap.
  3. Cauchy-interlaced scan_loc.icp() u_perp on off-center circular rooms / curved arcs,
     skewed corridors, sparse 16-pt scans, and r2_aid eigenvector sign-flip bugs.
  4. Online CG/trim _update_tilt_bias() corruption under steady cruise drag & wind+yaw,
     blinding ekf_pois during a subsequent log25 MTF-01 optical-flow aliasing attack.
  5. No-AprilTag RTH + OffboardExecutive handoff: ACTIVE_RTH->HOLDING permanent deadlock,
     vio_loss_rth 0.05 s self-kill, merge_depth_memory() shadow-cell & clock-jump traps,
     <0.55 m low-hover acquire trap, and rapid disarm/rearm between 20 Hz ticks.
  6. Cross-module JSON contracts across pos_supervisor, imu_health, obstacle_px4,
     offboard_node, bench_ctl, preflight, and flight_console.

Run:
  QT_QPA_PLATFORM=offscreen python3 -W error::ResourceWarning -m unittest -v real/laptop/test_redteam_postfix.py
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO_ROOT, "real", "jetson")
LOOPCLOSE_DIR = os.path.join(REPO_ROOT, "real", "loopclose")
LAPTOP_DIR = os.path.join(REPO_ROOT, "real", "laptop")
for _d in (JETSON_DIR, LOOPCLOSE_DIR, LAPTOP_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import bench_ctl as bc  # noqa: E402
import belly_flow as bf  # noqa: E402
from belly_vel import BellyVel  # noqa: E402
import imu_health as ih  # noqa: E402
import mission_nav as mnav  # noqa: E402
import obstacle_px4 as obpx  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node as onode  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import preflight as pf  # noqa: E402
import rth  # noqa: E402
import scan_loc as sl  # noqa: E402

CALIB_PATH = os.path.join(JETSON_DIR, "belly_calib.json")


def _q_wxyz_to_xyzw(q):
    return (q[1], q[2], q[3], q[0])


def _belly_packet_for_vel(bv, t, vf, vr, wz, h=1.0, dt=1.0 / 15.0, nin=60):
    """Synthesize a physically exact belly_flow UDP packet for body velocity (vf, vr) and yaw rate wz."""
    v_eff = np.array([vf, vr], dtype=np.float64) + wz * bv.lever
    trans = bv.Q.dot(v_eff) * bv.k / h * dt
    return {"t": t, "dt": dt, "dx": float(trans[0]), "dy": float(trans[1]), "nin": int(nin)}


def _scan_from_wall_pts(pts, pose, n=120, rmax=8.0):
    R = sl.rot2(-pose[2])
    rel = (pts - pose[:2]) @ R.T
    d = np.hypot(rel[:, 0], rel[:, 1])
    rel = rel[(d > 0.2) & (d < rmax)]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    rel = rel[np.argsort(ang)]
    step = max(1, len(rel) // max(1, n))
    return rel[::step][:n]


# =============================================================================
# TARGET 1: DOUBLE-HOLD CHAINING & SAFETY-GATE BYPASSES (belly_vel + pos_supervisor)
# =============================================================================


class TestRT1BellyDoubleHoldAndGateBypass(unittest.TestCase):
    """Coupled end-to-end attacks on BellyVel.velocity() -> PositionSupervisor.filter_belly_vel()."""

    def test_rt01_double_hold_chaining_exceeds_350ms_cap(self):
        """[P1 RT-01] pos_supervisor.py:2716-2733,4718-4719 + belly_vel.py:475-506:
        BellyVel emits untagged 'ok yaw hold' for 0.35 s, which filter_belly_vel() caches as live;
        when BellyVel expires, filter_belly_vel() chains a SECOND 0.35 s holdover (0.65-0.70 s total,
        0.91 s past the last real camera frame!)."""
        bv = BellyVel(CALIB_PATH, flag_path=None, enabled=True)
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=True)
        yaw = 0.0
        dt = 0.05
        last_live_t = None
        last_sup_emit_t = None
        sup_hold_after_bv_expired = 0
        for i in range(44):
            t = 10.0 + i * dt
            yaw = ps.wrap_pi(yaw + 0.5 * dt)
            q = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
            vx, vy = 0.3 * math.cos(yaw), 0.3 * math.sin(yaw)
            bv.on_att(t, q)
            bv.on_gyro(t, 0.0, 0.0, 0.5)
            bv.on_lpos(t, vx, vy, 0.0, 1.0, True)
            sup.on_ekf_att(t, q)
            sup.on_ekf_gyro(t, 0.5 * dt, 0.5)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.0, vx, vy, 0.0, 1.0, True, True)
            if i <= 15:
                bv.on_frame(_belly_packet_for_vel(bv, t, 0.3, 0.0, 0.5))
            r_bv = bv.velocity(t)
            r_sup = sup.filter_belly_vel(t, r_bv)
            if r_bv is not None and bv.why in ("ok", "ok yaw", "ok ground", "ok soft"):
                last_live_t = t
            if r_sup is not None:
                last_sup_emit_t = t
            if r_bv is None and r_sup is not None and i > 15:
                sup_hold_after_bv_expired += 1
        total_hold_s = last_sup_emit_t - last_live_t
        self.assertEqual(
            sup_hold_after_bv_expired, 0,
            "RT-01 double-hold chaining: filter_belly_vel() emitted %d extra ticks after BellyVel's "
            "0.35 s yaw hold expired (total holdover %.2f s > 0.35 s cap!)"
            % (sup_hold_after_bv_expired, total_hold_s),
        )
        self.assertLessEqual(
            total_hold_s, 0.36,
            "RT-01 coupled holdover duration %.2f s exceeded 0.35 s safety cap!" % total_hold_s,
        )

    def test_rt02a_white_floor_during_yaw_turn_leaks_and_blocks_vio_vel(self):
        """[P1 RT-02a] pos_supervisor.py:2719-2734,4718-4728:
        Over a blank white floor (dx=NaN, nin=0) during a yaw turn, BellyVel properly returns None
        ('tracking weak'), yet filter_belly_vel() resurrects stale cached velocity for 0.35 s (7 ticks),
        leaking stale flow onto a blank floor AND blocking healthy sup.vio_velocity() fallback!"""
        bv = BellyVel(CALIB_PATH, flag_path=None, enabled=True)
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=True)
        yaw = 0.0
        dt = 0.05
        white_floor_leaks = 0
        for i in range(30):
            t = 20.0 + i * dt
            yaw = ps.wrap_pi(yaw + 0.5 * dt)
            q = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
            vx, vy = 0.3 * math.cos(yaw), 0.3 * math.sin(yaw)
            bv.on_att(t, q)
            bv.on_gyro(t, 0.0, 0.0, 0.5)
            bv.on_lpos(t, vx, vy, 0.0, 1.0, True)
            sup.on_ekf_att(t, q)
            sup.on_ekf_gyro(t, 0.5 * dt, 0.5)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.0, vx, vy, 0.0, 1.0, True, True)
            if i <= 10:
                bv.on_frame(_belly_packet_for_vel(bv, t, 0.3, 0.0, 0.5))
            else:
                bv.on_frame({"t": t, "dt": 1.0 / 15.0, "dx": float("nan"), "dy": float("nan"), "nin": 0})
            r_bv = bv.velocity(t)
            r_sup = sup.filter_belly_vel(t, r_bv)
            if i > 10 and r_bv is None and r_sup is not None:
                white_floor_leaks += 1
        self.assertEqual(
            white_floor_leaks, 0,
            "RT-02a white-floor leak: filter_belly_vel() leaked %d ticks of stale velocity after "
            "BellyVel rejected blank white floor ('tracking weak'), blocking vio_velocity() fallback!"
            % white_floor_leaks,
        )

    def test_rt02b_filter_belly_vel_bypasses_crash_spin_flag_off_disagree_and_height_gates(self):
        """[P1 RT-02b] pos_supervisor.py:2719-2734:
        When BellyVel returns None due to (1) crash spin (4.0 rad/s), (2) operator kill switch
        enabled=False, (3) 'disagrees with EKF', or (4) 'height' fault, filter_belly_vel() ignores
        all of those gates and still emits stale velocity!"""
        cases = []
        # Case 1: Crash spin (wz = 4.0 rad/s > BellyVel's 1.20 rad/s upper bound)
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=True)
        q0 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        sup.on_ekf_att(10.0, q0)
        sup.on_ekf_gyro(10.0, 0.025, 0.5)
        sup.filter_belly_vel(10.0, ([0.2, 0.0, 0.0], [0.02, 0.02, 100.0]))
        q1 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.2)
        sup.on_ekf_att(10.05, q1)
        sup.on_ekf_gyro(10.05, 0.2, 4.0)  # 4.0 rad/s = 229 deg/s crash spin!
        out_spin = sup.filter_belly_vel(10.05, None)
        if out_spin is not None:
            cases.append("crash_spin_4rads")

        # Case 2: Operator kill switch enabled=False ("off (flag file)")
        bv = BellyVel(CALIB_PATH, flag_path=None, enabled=True)
        sup2 = ps.PositionSupervisor(allow_lidar=True, allow_vio=True)
        yaw = 0.0
        for i in range(8):
            t = 30.0 + i * 0.05
            yaw = ps.wrap_pi(yaw + 0.5 * 0.05)
            q = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
            vx, vy = 0.2 * math.cos(yaw), 0.2 * math.sin(yaw)
            bv.on_att(t, q)
            bv.on_gyro(t, 0.0, 0.0, 0.5)
            bv.on_lpos(t, vx, vy, 0.0, 1.0, True)
            sup2.on_ekf_att(t, q)
            sup2.on_ekf_gyro(t, 0.5 * 0.05, 0.5)
            sup2.on_ekf_lpos(t, 0.0, 0.0, -1.0, vx, vy, 0.0, 1.0, True, True)
            bv.on_frame(_belly_packet_for_vel(bv, t, 0.2, 0.0, 0.5))
            if i == 6:
                bv.enabled = False  # operator disabled via /data/.belly_vel = 0!
            r_bv = bv.velocity(t)
            r_sup = sup2.filter_belly_vel(t, r_bv)
            if i >= 6 and r_bv is None and r_sup is not None:
                cases.append("operator_flag_off")
                break

        # Case 3: EKF disagreement + rangefinder/height fault
        bv3 = BellyVel(CALIB_PATH, flag_path=None, enabled=True)
        sup3 = ps.PositionSupervisor(allow_lidar=True, allow_vio=True)
        yaw = 0.0
        for i in range(8):
            t = 40.0 + i * 0.05
            yaw = ps.wrap_pi(yaw + 0.5 * 0.05)
            q = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
            vx, vy = 0.2 * math.cos(yaw), 0.2 * math.sin(yaw)
            bv3.on_att(t, q)
            bv3.on_gyro(t, 0.0, 0.0, 0.5)
            # Height drops to 0.05 m (below h_min=0.12 m) at i==6
            h_cur = 1.0 if i < 6 else 0.05
            bv3.on_lpos(t, vx, vy, 0.0, h_cur, True)
            sup3.on_ekf_att(t, q)
            sup3.on_ekf_gyro(t, 0.5 * 0.05, 0.5)
            sup3.on_ekf_lpos(t, 0.0, 0.0, -h_cur, vx, vy, 0.0, h_cur, True, True)
            bv3.on_frame(_belly_packet_for_vel(bv3, t, 0.2, 0.0, 0.5, h=h_cur))
            r_bv = bv3.velocity(t)
            r_sup = sup3.filter_belly_vel(t, r_bv)
            if i >= 6 and r_bv is None and r_sup is not None:
                cases.append("height_fault_0.05m")
                break

        self.assertEqual(
            cases, [],
            "RT-02b filter_belly_vel() bypassed BellyVel safety gates: %s" % (", ".join(cases),),
        )

    def test_rt02c_filter_belly_vel_uninitialized_ekf_yaw_bogus_rotation(self):
        """[P2 RT-02c] pos_supervisor.py:2715-2716,2708:
        If filter_belly_vel() caches a frame while self.ekf_yaw is None, it stores lyaw=0.0;
        once real ekf_yaw=2.5 rad arrives 0.05 s later, dy=2.5 rad falsely rejects a genuine
        steady velocity as a >1.1 m/s spike (or rotates holdover velocity by 143 deg)."""
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=True)
        # First sample arrives before first on_ekf_att (self.ekf_yaw is None)
        out1 = sup.filter_belly_vel(10.0, ([0.8, 0.0, 0.0], [0.02, 0.02, 100.0]))
        self.assertIsNotNone(out1)
        # Now real EKF attitude arrives at yaw = +2.5 rad with identical body velocity [0.8, 0.0]
        q = ps.quat_from_rpy_wxyz(0.0, 0.0, 2.5)
        sup.on_ekf_att(10.05, q)
        out2 = sup.filter_belly_vel(10.05, ([0.8, 0.0, 0.0], [0.02, 0.02, 100.0]))
        self.assertIsNotNone(
            out2,
            "RT-02c bogus spike rejection: lyaw=0.0 stored while ekf_yaw was None caused 143 deg "
            "fake rotation when ekf_yaw=2.5 rad arrived!",
        )

    def test_clean_belly_flow_to_belly_vel_white_floor_pipeline(self):
        """[CLEAN INVARIANT] Coupled belly_flow.Tracker -> BellyVel rejects noisy blank white floor."""
        rng = np.random.RandomState(42)
        trk = bf.Tracker(320, 240)
        bv = BellyVel(CALIB_PATH, flag_path=None, enabled=True)
        q0 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        sent = 0
        for i in range(15):
            t = 5.0 + i * (1.0 / 15.0)
            img = np.clip(220.0 + rng.normal(0.0, 4.0, (240, 320)), 0, 255).astype(np.uint8)
            dx, dy, _dyaw, nin = trk.step(img, t)
            bv.on_att(t, q0)
            bv.on_gyro(t, 0.0, 0.0, 0.0)
            bv.on_lpos(t, 0.0, 0.0, 0.0, 1.0, True)
            bv.on_frame({"t": t, "dt": 1.0 / 15.0, "dx": dx, "dy": dy, "nin": nin})
            if bv.velocity(t) is not None:
                sent += 1
        self.assertEqual(sent, 0, "Noisy blank white floor should yield 0 belly_vel outputs")


# =============================================================================
# TARGET 2: CORRIDOR-SLIDE GUARD FALSE POSITIVES & AUTOMAP (pos_supervisor L27-1)
# =============================================================================


class TestRT2CorridorSlideGuardAndAutoMap(unittest.TestCase):
    """Attacks on lidar_prior_err_cap=0.45 m, _lidar_err_hist slide_rej, and AutoMap.record_fix."""

    def test_rt03a_legitimate_ekf_drift_relock_thrash_from_prior_cap(self):
        """[P1 RT-03a] pos_supervisor.py:2065-2075,2259-2277:
        After legitimate 1.5 m EKF drift during a VIO/lidar outage, wide search achieves a clean
        rank=3 inl=1.00 'relock'. On the VERY NEXT scan (+0.1 s), lidar_prior_err_cap=0.45 m
        clamps ex_off=-1.50 m -> -0.45 m, snapping prior_ekf +1.05 m off the true room walls
        outside ICP's capture basin and triggering an infinite relock->drop->relock thrash loop!"""
        xs = np.linspace(-3.0, 3.0, 240)
        room = np.vstack([
            np.column_stack([xs, np.full_like(xs, 3.0)]),
            np.column_stack([xs, np.full_like(xs, -3.0)]),
            np.column_stack([np.full_like(xs, 3.0), xs]),
            np.column_stack([np.full_like(xs, -3.0), xs]),
        ])
        gm = sl.GridMap.build(room, res=0.05)
        L_room = room[::4]
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=False)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = True
        q0 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)

        relocked_once = False
        dropped_after_relock = False
        ex_ekf = 1.50
        for step_i in range(15):
            t = 50.0 + step_i * 0.1
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, ex_ekf, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
            prior, need_search, _ek = sup.map_prior_from_ekf(t)
            if need_search:
                ps_s, _ = sl.search(gm, L_room, prior, xy=1.8, yaw_deg=15.0)
                fix = sl.icp(gm, L_room, ps_s)
            else:
                fix = sl.icp(gm, L_room, prior)
                if ps._should_lidar_search(need_search, fix, False, 0.50, 24):
                    ps_s, _ = sl.search(gm, L_room, prior, xy=0.6, yaw_deg=15.0)
                    fix_s = sl.icp(gm, L_room, ps_s)
                    if ps._accept_search_fix(need_search, fix, fix_s, prior, 0.50, 24):
                        fix = fix_s
            if fix is not None:
                st = sup.on_lidar_fix(
                    t, fix["pose"], fix["rank"], fix["inl"], fix["n"], now=t,
                    u_perp=fix.get("u_perp"), lxy=fix.get("lxy"), thr=fix.get("thr"),
                )
            else:
                st = sup.on_lidar_fix(t, None, 0, 0.0, 0, now=t)
            if st == "relock":
                relocked_once = True
            elif relocked_once and sup.lidar_lost:
                dropped_after_relock = True
            # Even with realistic PX4 EV_pos pull (~0.36 m/s max), EKF moves <= 0.036 m per 0.1 s tick
            if not sup.lidar_lost and ex_ekf > 0.0:
                ex_ekf = max(0.0, ex_ekf - 0.036)

        self.assertTrue(relocked_once, "Wide search should initially relock at 1.5 m drift")
        self.assertFalse(
            dropped_after_relock,
            "RT-03a relock-drop thrash: after clean rank=3 inl=1.00 relock at 1.5 m EKF drift, "
            "lidar_prior_err_cap=0.45 m snapped ICP prior +1.05 m off true walls and dropped lock!",
        )

    def test_rt03b_slide_rej_false_drops_strong_static_rank3_under_ekf_drift(self):
        """[P1 RT-03b] pos_supervisor.py:2321-2343:
        Under gradual legitimate 0.25 m/s EKF drift (below ekf_pois threshold) while lidar holds a
        rock-solid static-wall lock (rank=3, inl=0.98, n=180, lxy0=400, lx=0.00 constant!),
        _lidar_err_hist slide_rej ignores inl/lxy and static lidar pose and forces lidar_lost=True!"""
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=False)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = False
        q0 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        slide_rejs = 0
        lost_ever = False
        for i in range(25):
            t = 10.0 + i * 0.1
            ex = 0.25 * (i * 0.1)  # smooth 0 -> 0.60 m EKF drift while drone stays at (0, 0)
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, ex, 0.0, -1.0, 0.25, 0.0, 0.0, 1.0, True, True)
            st = sup.on_lidar_fix(
                t, (0.0, 0.0, 0.0), 3, 0.98, 180, now=t, lxy=(400.0, 450.0), thr=12.0
            )
            if st == "slide_rej":
                slide_rejs += 1
            if sup.lidar_lost:
                lost_ever = True
        self.assertFalse(
            lost_ever or slide_rejs > 0,
            "RT-03b false slide_rej: dropped rock-solid static-wall rank=3 (inl=0.98, n=180, lxy0=400) "
            "lock under legitimate 0.25 m/s EKF drift (slide_rejs=%d, lidar_lost=%s)!"
            % (slide_rejs, lost_ever),
        )

    def test_clean_automap_blocks_corridor_slid_and_admits_clean_frontier(self):
        """[CLEAN INVARIANT] AutoMap.record_fix(..., raw_ekf=...) blocks >0.30 m corridor slides
        while admitting clean <=0.20 m frontier scans."""
        xs = np.linspace(-2.0, 2.0, 160)
        pts = np.vstack([
            np.column_stack([xs, np.full_like(xs, 2.0)]),
            np.column_stack([xs, np.full_like(xs, -2.0)]),
        ])
        gm = sl.GridMap.build(pts, res=0.05)
        with tempfile.TemporaryDirectory() as td:
            am = ps.AutoMap(map_dir=td, mode="auto")
            am.status = "ready"
            am.active_map_path = os.path.join(td, "test.npz")
            L_novel = np.column_stack([np.linspace(2.5, 4.5, 60), np.full(60, 2.0)])
            # Slid scan: agrees with slid prior_ekf (0.05 m), but 0.60 m away from raw_ekf -> MUST reject
            am.record_fix(
                10.0, L_novel, (0.60, 0.0, 0.0), (0.55, 0.0, 0.0), "ok", 3, 0.85,
                0.2, 2.0, gm, lxy=(50.0, 100.0), raw_ekf=(0.0, 0.0, 0.0),
            )
            self.assertEqual(am._ext_scans, 0, "AutoMap admitted a 0.60 m corridor-slid scan!")
            # Clean frontier scan: agrees with both prior_ekf and raw_ekf -> MUST admit
            am.record_fix(
                11.0, L_novel, (0.05, 0.0, 0.0), (0.0, 0.0, 0.0), "ok", 3, 0.85,
                0.2, 2.0, gm, lxy=(50.0, 100.0), raw_ekf=(0.0, 0.0, 0.0),
            )
            self.assertEqual(am._ext_scans, 1, "AutoMap failed to admit a clean frontier scan!")


# =============================================================================
# TARGET 3: CAUCHY-INTERLACED u_perp & r2_aid (scan_loc + pos_supervisor L27-2)
# =============================================================================


class TestRT3CauchyUPerpAndR2Aid(unittest.TestCase):
    """Fuzz scan_loc.icp() geometry & pos_supervisor r2_aid for yaw/wall aliasing."""

    def test_rt04_offcenter_circular_room_and_curved_arc_bogus_u_perp(self):
        """[P1 RT-04] scan_loc.py:700-710:
        abs(V[2, 0]) < 0.7 only rejects circular rooms near the origin (r_off < 1.45 m).
        At r_off = 1.5..2.2 m in a 3.0 m circular room (or 120-deg curved wall arc), orbital
        symmetry yields |V[2, 0]| = 1.4 / sqrt(r_off^2 + 1.4^2) = 0.54..0.68 < 0.70, so icp()
        emits non-None u_perp with COMPLETELY UNOBSERVABLE YAW (cov_yaw_std = 38-49 rad!),
        which pos_supervisor feeds into PX4 EKF2 at yaw_std = 0.10 rad!"""
        th_all = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
        wall_circ = np.column_stack([3.0 * np.cos(th_all), 3.0 * np.sin(th_all)])
        gm_circ = sl.GridMap.build(wall_circ, res=0.05)

        bad_cases = []
        for r_off in (1.5, 2.0, 2.2):
            L = _scan_from_wall_pts(wall_circ, np.array([r_off, 0.0, 0.0]), n=180)
            fix = sl.icp(gm_circ, L, np.array([r_off, 0.15, 0.10]))
            self.assertIsNotNone(fix)
            yaw_std = math.sqrt(float(fix["cov"][2, 2]))
            if fix["rank"] == 2 and fix["u_perp"] is not None and yaw_std > 1.0:
                bad_cases.append("circle(r_off=%.1f m, cov_yaw_std=%.1f rad)" % (r_off, yaw_std))

        th_arc = np.linspace(-math.pi / 3.0, math.pi / 3.0, 300)
        wall_arc = np.column_stack([3.0 * np.cos(th_arc), 3.0 * np.sin(th_arc)])
        gm_arc = sl.GridMap.build(wall_arc, res=0.05)
        L_arc = _scan_from_wall_pts(wall_arc, np.array([1.8, 0.0, 0.0]), n=80)
        fix_arc = sl.icp(gm_arc, L_arc, np.array([1.8, 0.10, 0.08]))
        if fix_arc is not None and fix_arc["rank"] == 2 and fix_arc["u_perp"] is not None:
            yaw_std_a = math.sqrt(float(fix_arc["cov"][2, 2]))
            if yaw_std_a > 1.0:
                bad_cases.append("arc120(r_off=1.8 m, cov_yaw_std=%.1f rad)" % yaw_std_a)

        self.assertEqual(
            bad_cases, [],
            "RT-04 bogus u_perp on rotationally degenerate geometry with unobservable yaw: %s"
            % (", ".join(bad_cases),),
        )

    def test_rt05a_r2_aid_sign_flip_accepts_opposite_wall_alias(self):
        """[P1 RT-05a] pos_supervisor.py:2221-2235:
        r2_aid checks sign-invariant abs(u_ned . pu) > 0.85, but compares raw signed
        abs(c_raw - pc) < 0.25 without aligning eigenvector sign! A 1.60 m jump to the
        opposite wall (err=+0.80 -> -0.80) with flipped u_perp ((+1,0) -> (-1,0)) produces
        c_raw = pc = +0.80 -> abs(c_raw - pc) = 0.00 -> ACCEPTED as 'r2_aid'!"""
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=False)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = True
        q0 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        sup.on_ekf_att(10.0, q0)
        sup.on_ekf_lpos(10.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
        s1 = sup.on_lidar_fix(
            10.0, (0.80, 0.0, 0.0), 2, 0.90, 40, now=10.0, u_perp=(1.0, 0.0), lxy=(0.0, 40.0), thr=5.0
        )
        self.assertEqual(s1, "r2_wait")
        sup.on_ekf_att(10.2, q0)
        sup.on_ekf_lpos(10.2, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
        s2 = sup.on_lidar_fix(
            10.2, (-0.80, 0.0, 0.0), 2, 0.90, 40, now=10.2, u_perp=(-1.0, 0.0), lxy=(0.0, 40.0), thr=5.0
        )
        self.assertNotEqual(
            s2, "r2_aid",
            "RT-05a opposite-wall alias accepted: 1.60 m jump (+0.80 -> -0.80 m) with flipped "
            "u_perp sign passed r2_aid 2-fix confirmation!",
        )

    def test_rt05b_r2_aid_sign_flip_rejects_identical_consistent_scans(self):
        """[P1 RT-05b] pos_supervisor.py:2221-2235:
        Two identical true corridor fixes (err=+0.50 m) whose np.linalg.eigh() eigenvector flips
        sign ((+1,0) -> (-1,0)) get falsely rejected (c_raw=+0.50 vs -0.50 -> diff=1.00 m >= 0.25 m)!"""
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=False)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = True
        q0 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        sup.on_ekf_att(10.0, q0)
        sup.on_ekf_lpos(10.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
        s1 = sup.on_lidar_fix(
            10.0, (0.50, 0.0, 0.0), 2, 0.90, 40, now=10.0, u_perp=(1.0, 0.0), lxy=(0.0, 40.0), thr=5.0
        )
        self.assertEqual(s1, "r2_wait")
        sup.on_ekf_att(10.2, q0)
        sup.on_ekf_lpos(10.2, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
        s2 = sup.on_lidar_fix(
            10.2, (0.50, 0.0, 0.0), 2, 0.90, 40, now=10.2, u_perp=(-1.0, 0.0), lxy=(0.0, 40.0), thr=5.0
        )
        self.assertEqual(
            s2, "r2_aid",
            "RT-05b false rejection: two identical corridor fixes (+0.50 m) rejected as %r "
            "solely because u_perp eigenvector flipped sign!" % (s2,),
        )

    def test_clean_cauchy_interlaced_corridors_and_sparse16_recover_u_perp(self):
        """[CLEAN INVARIANT] Asymmetric rotated corridor, sparse 16-pt corridor, and 90-deg L-corridor
        all behave cleanly and r2_aid leaks zero along-corridor offset."""
        xs = np.linspace(-6.0, 6.0, 480)
        w_raw = np.vstack([
            np.column_stack([xs, np.full_like(xs, 1.3)]),
            np.column_stack([xs, np.full_like(xs, -1.3)]),
        ])
        rot = sl.rot2(math.radians(37.0))
        w_rot = w_raw @ rot.T
        gm_rot = sl.GridMap.build(w_rot, res=0.05)
        p_true = np.array([0.0, 0.6, math.radians(37.0)])
        L_asym = _scan_from_wall_pts(w_rot, p_true, n=60)
        L_fwd = L_asym[L_asym[:, 0] > -0.5]
        fix = sl.icp(gm_rot, L_fwd, p_true + np.array([0.0, 0.05, 0.04]))
        self.assertIsNotNone(fix)
        self.assertEqual(fix["rank"], 2)
        self.assertIsNotNone(fix["u_perp"])
        true_n = np.array([-math.sin(math.radians(37.0)), math.cos(math.radians(37.0))])
        self.assertGreater(abs(float(np.dot(fix["u_perp"], true_n))), 0.98)
        self.assertLess(math.sqrt(float(fix["cov"][2, 2])), 0.5)

        # Sparse 16-pt corridor
        gm_c = sl.GridMap.build(w_raw, res=0.05)
        L16 = _scan_from_wall_pts(w_raw, np.array([0.0, 0.0, 0.0]), n=16)
        fix16 = sl.icp(gm_c, L16, np.array([0.0, 0.05, 0.02]))
        self.assertIsNotNone(fix16)
        self.assertEqual(fix16["rank"], 2)
        self.assertIsNotNone(fix16["u_perp"])

        # Zero along-corridor leakage in r2_aid
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=False)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = True
        q0 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        for ti in (10.0, 10.2):
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
            # Huge bogus 5.0 m along-corridor (x) offset, true 0.30 m cross-wall (y) offset
            st = sup.on_lidar_fix(
                ti, (5.0, -0.30, 0.0), 2, 0.90, 20, now=ti, u_perp=(0.0, 1.0), lxy=(0.0, 20.0), thr=5.0
            )
        self.assertEqual(st, "r2_aid")
        self.assertAlmostEqual(sup.lidar_fix["x"], 0.0, places=4)
        self.assertAlmostEqual(sup.lidar_fix["y"], 0.30, places=4)


# =============================================================================
# TARGET 4: ONLINE CG/TRIM TILT BIAS VS WIND / CRUISE + LOG25 ALIASING
# =============================================================================


class TestRT4OnlineTiltBiasVsWindAndAliasing(unittest.TestCase):
    """Closed-loop attacks proving _update_tilt_bias() + absolute vio_phys_err gate blind ekf_pois."""

    def test_rt06a_cruise_drag_corrupts_tilt_bias_and_blinds_log25_alias(self):
        """[P1 RT-06a] pos_supervisor.py:2483-2526,2589-2604:
        _update_tilt_bias() has NO speed cap. Steady 2.0 m/s indoor cruise (6 deg realistic fuselage
        drag pitch) teaches _tilt_bias_b = +0.73 m/s^2. When the drone brakes to hover over a shiny
        white floor and MTF-01 optical flow aliases (+1.5 m/s EKF runaway), vio_phys_err >> 0.25 m/s
        COMPLETELY BLINDS ekf_pois (0 events) and falsely re-anchors healthy VIO onto poisoned EKF!"""
        sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True)
        dt = 0.05
        t = 10.0
        x = 0.0
        p_cruise = math.radians(-6.0)
        for _ in range(120):
            t += dt
            x += 2.0 * dt
            q = ps.quat_from_rpy_wxyz(0.0, p_cruise, 0.0)
            sup.on_ekf_att(t, q)
            sup.on_ekf_lpos(t, x, 0.0, -1.2, 2.0, 0.0, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [x, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        bias_after_cruise = list(sup._tilt_bias_b)
        # Smooth 1.5 s brake 2.0 -> 0.0 m/s
        v_cur = 2.0
        for _ in range(30):
            t += dt
            a_dec = -2.0 / 1.5
            v_cur = max(0.0, v_cur + a_dec * dt)
            x += v_cur * dt
            p_brk = math.atan(-(a_dec + 0.15 * v_cur) / 9.81)
            q = ps.quat_from_rpy_wxyz(0.0, p_brk, 0.0)
            sup.on_ekf_att(t, q)
            sup.on_ekf_lpos(t, x, 0.0, -1.2, v_cur, 0.0, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [x, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        # Hover over shiny white floor + log25 MTF-01 optical-flow aliasing (+1.5 m/s EKF runaway!)
        x_ekf = x
        for i in range(30):
            t += dt
            q = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
            vx_ekf = min(1.5, 1.5 * (i * dt))
            x_ekf += vx_ekf * dt
            sup.on_ekf_att(t, q)
            sup.on_ekf_lpos(t, x_ekf, 0.0, -1.2, vx_ekf, 0.0, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [x, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        self.assertGreater(
            sup.ekf_poison_events, 0,
            "RT-06a cruise drag blinded ekf_pois: _tilt_bias_b learned %s during 2.0 m/s cruise -> "
            "ekf_poison_events=%d, vio_reanchors=%d during +1.5 m/s MTF-01 alias!"
            % ([round(v, 3) for v in bias_after_cruise], sup.ekf_poison_events, sup.vio_reanchors),
        )

    def test_rt06b_wind_plus_yaw180_corrupts_tilt_bias_and_blinds_log25_alias(self):
        """[P1 RT-06b] pos_supervisor.py:2483-2526,2589-2604:
        Hovering in a steady 4.5 deg North wind teaches body-frame _tilt_bias_b = +0.75 m/s^2.
        After a smooth 3 s 180 deg yaw turn, world wind reverses in body frame -> doubled residual
        (1.44 m/s) blinds ekf_pois (0 events) during a +1.8 m/s MTF-01 aliasing attack!"""
        sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True)
        a_wind_n = 9.81 * math.tan(math.radians(4.5))
        dt = 0.05
        t = 10.0
        for _ in range(100):
            t += dt
            q = ps.quat_from_rpy_wxyz(0.0, -math.atan(a_wind_n / 9.81), 0.0)
            sup.on_ekf_att(t, q)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [0.0, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        for i in range(60):
            t += dt
            yaw = math.pi * (i + 1) / 60.0
            ax_b, ay_b = math.cos(yaw) * a_wind_n, -math.sin(yaw) * a_wind_n
            pitch = -math.atan(ax_b / 9.81)
            roll = math.atan(ay_b * math.cos(pitch) / 9.81)
            q = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
            sup.on_ekf_att(t, q)
            sup.on_ekf_gyro(t, math.pi / 60.0, math.pi / 3.0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [0.0, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        ye = 0.0
        for i in range(40):
            t += dt
            q = ps.quat_from_rpy_wxyz(0.0, math.atan(a_wind_n / 9.81), math.pi)
            vy_ekf = min(1.8, 1.5 * (i * dt))
            ye += vy_ekf * dt
            sup.on_ekf_att(t, q)
            sup.on_ekf_gyro(t, 0.0, 0.0)
            sup.on_ekf_lpos(t, 0.0, ye, -1.2, 0.0, vy_ekf, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [0.0, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        self.assertGreater(
            sup.ekf_poison_events, 0,
            "RT-06b wind+yaw180 blinded ekf_pois: _tilt_bias_b=%s -> ekf_poison_events=%d, "
            "vio_reanchors=%d during +1.8 m/s MTF-01 aliasing!"
            % ([round(v, 3) for v in sup._tilt_bias_b], sup.ekf_poison_events, sup.vio_reanchors),
        )

    def test_rt06c_sustained_9deg_wind_blinds_ekf_pois_during_mtf01_alias(self):
        """[P1 RT-06c] pos_supervisor.py:2594-2599:
        In sustained 9 deg horizontal wind (> 8 deg bias cap), absolute gate vio_phys_err < 0.25
        rejects healthy VIO even when MTF-01 aliases EKF by +2.5 m/s perpendicular to the wind!"""
        sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True)
        p9 = math.radians(-9.0)
        dt = 0.05
        t = 10.0
        ye = 0.0
        for i in range(80):
            t += dt
            q = ps.quat_from_rpy_wxyz(0.0, p9, 0.0)
            vy_ekf = 0.0 if i < 30 else min(2.5, 2.0 * ((i - 30) * dt))
            ye += vy_ekf * dt
            sup.on_ekf_att(t, q)
            sup.on_ekf_lpos(t, 0.0, ye, -1.2, 0.0, vy_ekf, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [0.0, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        self.assertGreater(
            sup.ekf_poison_events, 0,
            "RT-06c sustained 9 deg wind blinded ekf_pois during +2.5 m/s MTF-01 alias "
            "(ekf_poison_events=%d, vio_reanchors=%d)!" % (sup.ekf_poison_events, sup.vio_reanchors),
        )

    def test_rt06d_vio_velocity_fallback_stays_active_in_wind_plus_yaw90_alias(self):
        """[P1 RT-06d] pos_supervisor.py:2730-2748 vs 3100-3105:
        In 4.5 deg wind -> 90 deg yaw -> +1.8 m/s MTF-01 aliasing, _check_ekf_poison() detects
        ekf_suspect=True and on_vio_pose() keeps healthy VIO alive using the wind-aware relative
        check (lines 3103-3105), but vio_velocity() (line 2730) still requires absolute
        last_vio_phys_err <= 0.40 and returns None (0/25 ticks!), starving PX4 of fallback EV_vel!"""
        sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True)
        a_wind_n = 9.81 * math.tan(math.radians(4.5))
        dt = 0.05
        t = 10.0
        for _ in range(100):
            t += dt
            q = ps.quat_from_rpy_wxyz(0.0, -math.atan(a_wind_n / 9.81), 0.0)
            sup.on_ekf_att(t, q)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [0.0, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        for i in range(40):
            t += dt
            yaw = (math.pi / 2.0) * (i + 1) / 40.0
            ax_b, ay_b = math.cos(yaw) * a_wind_n, -math.sin(yaw) * a_wind_n
            pitch = -math.atan(ax_b / 9.81)
            roll = math.atan(ay_b * math.cos(pitch) / 9.81)
            q = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
            sup.on_ekf_att(t, q)
            sup.on_ekf_gyro(t, (math.pi / 2.0) / 40.0, (math.pi / 2.0) / 2.0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [0.0, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
        ye = 0.0
        vv_sent = 0
        for i in range(40):
            t += dt
            roll = math.atan((-a_wind_n) / 9.81)
            q = ps.quat_from_rpy_wxyz(roll, 0.0, math.pi / 2.0)
            vy_ekf = min(1.8, 1.5 * (i * dt))
            ye += vy_ekf * dt
            sup.on_ekf_att(t, q)
            sup.on_ekf_gyro(t, 0.0, 0.0)
            sup.on_ekf_lpos(t, 0.0, ye, -1.2, 0.0, vy_ekf, 0.0, 1.2, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [0.0, 0.0, -1.2], _q_wxyz_to_xyzw(q), None, t, prealigned_ned=True, ext_quality=100)
            if i >= 15 and sup.vio_velocity(t) is not None:
                vv_sent += 1
        self.assertGreater(sup.ekf_poison_events, 0)
        self.assertGreater(
            vv_sent, 0,
            "RT-06d vio_velocity() starved PX4 (0/25 EV_vel ticks!) during active ekf_suspect "
            "in 4.5 deg wind + 90 deg yaw + 1.8 m/s MTF-01 alias (last_vio_err=%s, last_ekf_err=%s)!"
            % (sup.last_vio_phys_err, sup.last_ekf_phys_err),
        )


# =============================================================================
# TARGET 5: NO-TAG RTH + OFFBOARD HANDOFF (rth + offboard_exec + mission_nav)
# =============================================================================


class TestRT5NoTagRthAndOffboardHandoff(unittest.TestCase):
    """Attacks on ACTIVE_RTH->HOLDING deadlock, merge_depth_memory(), <0.55 m handoff, and rapid re-arm."""

    @staticmethod
    def _feed_exec(ex, t, nav=oe.NAV_OFFBOARD, src="lidar", q=100, pois=False, v_cell=4.0, armed=True):
        bins_ok = np.full(72, 400, dtype=np.int64)
        ex.update_status(
            t,
            oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED,
            nav,
            failsafe=False,
            pre_flight_checks_pass=True,
        )
        ex.update_land_detected(t, landed=False)
        ex.update_local_position(t, 2.0, 0.0, -1.2, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.2, dist_bottom_valid=True)
        ex.update_battery(t, v_cell * 4.0, 0.5, cell_count=4, connected=True)
        ex.update_vio(t, quality=q, lag_ms=10.0, source=src, ekf_vel_suspect=pois)
        ex.update_obstacles(t, bins_ok)

    def _enter_active_rth(self, ex):
        self._feed_exec(ex, 1.0, nav=oe.NAV_POSCTL)
        ex.set_home(1.0, 0.0, 0.0, 0.0, 0.0)
        ok, msg = ex.start_rth(1.0, height_m=1.1)
        self.assertTrue(ok, msg)
        for i in range(50):
            t = 1.0 + i * 0.05
            self._feed_exec(ex, t, nav=oe.NAV_OFFBOARD if t >= 3.05 else oe.NAV_POSCTL)
            if t >= 3.05:
                ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)

    def test_rt07a_active_rth_holding_deadlock_after_ekf_vel_suspect_clears(self):
        """[P0 RT-07a] offboard_exec.py:1636-1638,1697-1698,1778-1785:
        Transient ekf_vel_suspect during ACTIVE_RTH transitions to STATE_HOLDING (active_mode='rth').
        Once supervisor/EKF fully recovers (lidar q=100, ekf_vel_suspect=False), the drone NEVER
        resumes RTH — not even on low battery (line 1698 checks active_mode=='mission') — deadlocking
        in HOLDING until critical battery blindly lands it wherever it hovers!"""
        cfg = oe.ExecConfig(
            dry_run=False, require_rc=False, require_battery=True, require_obs=True,
            require_vio=True, vio_drop_timeout_s=2.0,
            rth_suspect_lidar_s=2.0,  # default 9 s: a lidar position rides out a short one; here it must hold first
        )
        ex = oe.OffboardExecutive(config=cfg)
        self._enter_active_rth(ex)
        # 2.5 s transient ekf_vel_suspect during ACTIVE_RTH -> HOLDING
        for i in range(55):
            t = 4.0 + i * 0.05
            self._feed_exec(ex, t, nav=oe.NAV_OFFBOARD, pois=True)
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_HOLDING)
        # Now supervisor fully recovers for 15 s (and battery drops to low_bat_rth_v_cell!)
        for i in range(150):
            t = 7.0 + i * 0.1
            self._feed_exec(ex, t, nav=oe.NAV_OFFBOARD, src="lidar", q=100, pois=False, v_cell=3.52)
            ex.step(t)
        self.assertEqual(
            ex.state, oe.STATE_ACTIVE_RTH,
            "RT-07a permanent RTH deadlock: stayed stuck in %s (active_mode=%s) after 15 s of "
            "healthy supervisor recovery + low battery!" % (ex.state, ex.active_mode),
        )

    def _mission_with_dropout(self, nav=oe.NAV_OFFBOARD):
        """Mission in flight, 2.5 s without a position source, then a healthy one again; returns the executive."""
        ex = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False, require_rc=False, require_battery=True, require_obs=True,
                                                       require_vio=True, vio_drop_timeout_s=2.0))
        self._enter_active_rth(ex)
        ex.state, ex.active_mode, ex.rth_ctrl = oe.STATE_ACTIVE_MISSION, "mission", None
        ex.mission_ctrl = mnav.MissionNav({"name": "m", "frame": "home_ned", "tasks": [
            {"type": "goto", "n": 8.0, "e": 0.0, "agl": 1.0}]})
        for i in range(60):
            t = 4.0 + i * 0.05
            self._feed_exec(ex, t, nav=oe.NAV_OFFBOARD, src="none", q=0)
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_HOLDING)
        for i in range(150):
            t = 7.0 + i * 0.05
            self._feed_exec(ex, t, nav=nav, src="lidar", q=100)
            ex.step(t)
        return ex

    def test_mission_goes_on_after_a_position_dropout(self):
        """2026-12-23: it hovered until the pilot or the battery ended the delivery; only RTH resumed."""
        self.assertEqual(self._mission_with_dropout().state, oe.STATE_ACTIVE_MISSION)

    def test_held_mission_does_not_resume_against_the_pilot(self):
        self.assertNotEqual(self._mission_with_dropout(nav=oe.NAV_POSCTL).state, oe.STATE_ACTIVE_MISSION)

    def test_rt07b_vio_loss_rth_self_kills_into_holding_on_next_tick(self):
        """[P0 RT-07b] offboard_exec.py:1138-1157,1770-1785:
        When ACTIVE_MISSION triggers vio_loss_rth on ekf_vel_suspect/none, start_rth() does NOT
        clear _vio_bad_since — so on the VERY NEXT 20 Hz tick (+0.05 s), _check_vio_health()
        immediately kills ACTIVE_RTH into permanent STATE_HOLDING!"""
        cfg = oe.ExecConfig(
            dry_run=False, require_rc=False, require_battery=True, require_obs=True,
            require_vio=True, vio_drop_timeout_s=2.0, vio_loss_action="rth",
        )
        ex = oe.OffboardExecutive(config=cfg)
        self._feed_exec(ex, 1.0, nav=oe.NAV_POSCTL)
        ex.set_home(1.0, 0.0, 0.0, 0.0, 0.0)
        ok, errs, m_norm = mnav.validate_mission({
            "id": "m1", "name": "test", "tasks": [{"type": "hover", "duration_s": 60.0}],
        })
        self.assertTrue(ok, errs)
        ex.start_mission(1.0, mnav.MissionNav(m_norm))
        for i in range(50):
            t = 1.0 + i * 0.05
            self._feed_exec(ex, t, nav=oe.NAV_OFFBOARD if t >= 3.05 else oe.NAV_POSCTL)
            if t >= 3.05:
                ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_MISSION)
        transitions = []
        for i in range(55):
            t = 4.0 + i * 0.05
            self._feed_exec(ex, t, nav=oe.NAV_OFFBOARD, pois=True)
            ex.step(t)
            if not transitions or transitions[-1][1] != ex.state:
                transitions.append((round(t, 2), ex.state))
        # Should NOT instantly bounce ACTIVE_MISSION -> ACTIVE_RTH -> HOLDING in 0.05 s
        instant_bounce = (
            len(transitions) >= 3
            and transitions[1][1] == oe.STATE_ACTIVE_RTH
            and transitions[2][1] == oe.STATE_HOLDING
            and (transitions[2][0] - transitions[1][0]) < 0.25
        )
        self.assertFalse(
            instant_bounce,
            "RT-07b vio_loss_rth 0.05 s self-kill: transitions=%s!" % (transitions,),
        )

    def test_rt08a_merge_depth_memory_shadow_cells_block_clear_home(self):
        """[P1 RT-08a] rth.py:436-480,1011-1014:
        _ObstacleMap.update() stamps 5 fake is_shadow=True cells 0.2..1.0 m behind a safe pillar
        (1.20 m from home > 0.70 m standoff). merge_depth_memory() fails to filter info[2] (is_shadow)
        and projects a phantom 20 cm obstacle directly on top of 100% clear home, aborting RTH!"""
        rc = rth.Return(heading=0.0, height=1.05)
        rc.cfg["standoff_m"] = 0.70
        bins_pillar = np.full(72, 800, dtype=np.int64)
        bins_pillar[0] = 130  # pillar 1.30 m ahead at (-1.2, 0) while drone is at (-2.5, 0)
        for i in range(6):
            rc.step(1.0 + i * 0.1, home=(2.5, 0.0), h=1.05, yaw=0.0, bins=bins_pillar,
                    fix=None, mapped=None, overhead=False)
        bins_clear = np.full(72, 800, dtype=np.int64)
        bins_clear[36] = 120  # pillar is 1.20 m behind drone at home (0, 0) — 100% clear!
        rc.phase = "acquire"
        rc.arrival = 2.0
        rc.step(2.1, home=(0.0, 0.0), h=1.05, yaw=0.0, bins=bins_clear,
                fix=None, mapped=(0.0, 0.0), overhead=False)
        self.assertNotEqual(
            rc.phase, "hold",
            "RT-08a phantom shadow cells aborted landing on 100%% clear home (1.20 m from pillar): "
            "reason=%r!" % (rc.reason,),
        )

    def test_rt08b_merge_depth_memory_clock_jump_in_acquire_freezes_stale_obstacle(self):
        """[P1 RT-08b] rth.py:459-461,1011-1014:
        During acquire/descend, _map.update() is skipped so a backward clock jump (100.5 -> 10.0 s)
        never purges future-stamped cells; merge_depth_memory() keeps stale obstacles alive for >100 s!"""
        rc = rth.Return(heading=0.0, height=1.05)
        rc.cfg["standoff_m"] = 0.70
        bins_obs = np.full(72, 800, dtype=np.int64)
        bins_obs[0] = 50
        for i in range(5):
            rc.step(100.0 + i * 0.1, home=(0.0, 0.0), h=1.05, yaw=0.0, bins=bins_obs,
                    fix=None, mapped=(0.0, 0.0), overhead=False)
        # Clock jumps backward to 10.0 s, 20 s elapse (> 15 s max_age!), obstacle gone
        rc.phase = "acquire"
        rc.arrival = 10.0
        bins_gone = np.full(72, 800, dtype=np.int64)
        rc.step(30.0, home=(0.0, 0.0), h=1.05, yaw=math.pi, bins=bins_gone,
                fix=None, mapped=(0.0, 0.0), overhead=False)
        self.assertNotEqual(
            rc.phase, "hold",
            "RT-08b backward clock jump in acquire froze future-stamped depth cell (t=100.4) "
            "beyond max_age=15 s at t=30.0: reason=%r!" % (rc.reason,),
        )

    def test_rt09_no_tag_acquire_lingers_below_55cm_floor(self):
        """[P1 RT-09] rth.py:1295-1306:
        acquire checks h < clear_home_min_h_m (0.50 m) instead of fallback_min_hover_h_m (0.55 m),
        so at h=0.52 m with no AprilTag it lingers in low optical-flow hover for the full 4.0 s!"""
        rc = rth.Return(heading=0.0, height=1.05)
        rc.phase = "acquire"
        rc.arrival = 10.0
        bins_clear = np.full(72, 800, dtype=np.int64)
        for i in range(15):
            rc.step(10.0 + i * 0.2, home=(0.0, 0.0), h=0.52, yaw=0.0, bins=bins_clear,
                    fix=None, mapped=(0.0, 0.0), overhead=False)
        self.assertNotEqual(
            rc.phase, "acquire",
            "RT-09 low-hover violation: no-tag acquire lingered 2.8 s at h=0.52 m "
            "(< fallback_min_hover_h_m=0.55 m)!",
        )

    def test_rt10_rapid_disarm_rearm_between_ticks_misses_cancel_and_wipes_home(self):
        """[P1 RT-10] offboard_exec.py:603-613:
        If the FC disarms and re-arms between two 20 Hz step() ticks while ACTIVE_RTH is running,
        update_status() never cancels active state and overwrites home to the current position!"""
        cfg = oe.ExecConfig(
            dry_run=False, require_rc=False, require_battery=True, require_obs=True, require_vio=True,
        )
        ex = oe.OffboardExecutive(config=cfg)
        self._enter_active_rth(ex)
        ex.update_status(4.01, oe.ARMING_STATE_DISARMED, oe.NAV_OFFBOARD, failsafe=False, pre_flight_checks_pass=True)
        ex.update_status(4.02, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, failsafe=False, pre_flight_checks_pass=True)
        ex.step(4.05)
        self.assertEqual(
            ex.state, oe.STATE_CANCELLED,
            "RT-10 rapid disarm+rearm between step() ticks left state=%s instead of CANCELLED "
            "(and overwrote home to (%.2f, %.2f))!" % (ex.state, ex.home["n"], ex.home["e"]),
        )

    def test_clean_rth_tier2_tier3_and_mission_land_safety_invariants(self):
        """[CLEAN INVARIANT] merge_depth_memory never overwrites UNKNOWN_CM; mission land downgrades
        abort_policy='land' to 'hold' when obstructed; simultaneous lidar+VIO+belly dropout stops holdover."""
        # 1. UNKNOWN_CM never overwritten by merge_depth_memory
        om = rth._ObstacleMap()
        bins_hit = np.full(72, 800, dtype=np.int64)
        bins_hit[0] = 60
        for i in range(4):
            om.update(1.0 + i * 0.1, (0.0, 0.0), 0.0, bins_hit, bins_hit * 0.01)
        bins_unk = np.full(72, rth.UNKNOWN_CM, dtype=np.int64)
        out_b, _ = om.merge_depth_memory(2.0, (0.0, 0.0), math.pi, bins_unk, np.zeros(72))
        self.assertTrue(np.all(out_b == rth.UNKNOWN_CM))

        # 2. Mission land never commands AUTO_LAND onto an obstructed spot even if abort_policy='land'
        ok, errs, m_norm = mnav.validate_mission({
            "id": "m_land", "name": "land_test",
            "tasks": [{"type": "land", "abort_policy": "land", "settle_s": 0.1}],
        })
        self.assertTrue(ok, errs)
        ctrl = mnav.MissionNav(m_norm)
        bins_obs = np.full(72, 400, dtype=np.int64)
        bins_obs[0] = 35  # obstacle inside reactive_hard_m
        act = ctrl.step_exec({
            "t": 1.0, "dt": 0.05, "fresh": True, "bins_fresh": True,
            "pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0), "yaw": 0.0, "h": 1.0,
            "home": {"valid": True, "n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0},
            "bins": bins_obs, "pilot_override": False,
        })
        self.assertFalse(act.get("request_land"), "Mission land requested AUTO_LAND onto obstructed spot!")
        self.assertEqual(act.get("mode"), "hold")

        # 3. Simultaneous lidar + VIO + belly dropout in PositionSupervisor expires holdover cleanly
        sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=True, holdover_s=1.0, holdover_vel_s=5.0)
        q0 = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        for i in range(6):
            t = 10.0 + i * 0.1
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, [0.0, 0.0, -1.0], _q_wxyz_to_xyzw(q0), None, t, prealigned_ned=True, ext_quality=100)
            sup.step(t, vel_aiding_ok=False)
        # Drop VIO + lidar + belly for 3.0 s
        out_after = None
        for i in range(30):
            t = 10.6 + i * 0.1
            sup.on_ekf_att(t, q0)
            sup.on_ekf_lpos(t, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, True, True)
            out_after = sup.step(t, vel_aiding_ok=False)
        self.assertIsNone(out_after)
        self.assertEqual(sup.active_source, "none")

    def test_clean_offboard_holding_no_auto_resume_on_ekf_reset(self):
        """[CLEAN INVARIANT] Wave-2 RTH auto-resume (_rth_paused_by_vio) must NEVER override an
        EKF reset hold or operator mission pause."""
        cfg = oe.ExecConfig(
            dry_run=False, require_rc=False, require_battery=True, require_obs=True,
            require_vio=True, vio_drop_timeout_s=2.0, ekf_reset_abort=True,
        )
        ex = oe.OffboardExecutive(config=cfg)
        self._enter_active_rth(ex)
        # Inject a 1.2 m EKF XY reset during ACTIVE_RTH -> HOLDING
        ex.update_local_position(
            4.05, 3.2, 0.0, -1.2, 0.0, 0.0, 0.0, 0.0,
            dist_bottom=1.2, dist_bottom_valid=True, xy_reset_counter=1,
        )
        ex.step(4.05)
        self.assertEqual(ex.state, oe.STATE_HOLDING)
        # Healthy VIO/lidar for 5 s must NOT auto-resume past an EKF reset!
        for i in range(50):
            t = 4.1 + i * 0.1
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, failsafe=False, pre_flight_checks_pass=True)
            ex.update_local_position(
                t, 3.2, 0.0, -1.2, 0.0, 0.0, 0.0, 0.0,
                dist_bottom=1.2, dist_bottom_valid=True, xy_reset_counter=1,
            )
            ex.update_battery(t, 16.0, 0.6, cell_count=4, connected=True)
            ex.update_vio(t, quality=100, lag_ms=10.0, source="lidar", ekf_vel_suspect=False)
            ex.update_obstacles(t, np.full(72, 400, dtype=np.int64))
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_HOLDING, "EKF reset hold must NOT auto-resume RTH!")


# =============================================================================
# TARGET 6: CROSS-MODULE JSON CONTRACTS (jetson producers -> laptop consumers)
# =============================================================================


class TestRT6CrossModuleJsonContracts(unittest.TestCase):
    """Verify exact JSON key contracts & defensive parsing across Jetson and laptop modules."""

    _app = None
    _td = None
    _orig_sess_dir = None
    _fc_mod = None
    _orig_starts = None
    _orig_say = None

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5 import QtWidgets
        cls._orig_sess_dir = pf.SESS_DIR
        cls._td = tempfile.mkdtemp(prefix="rt_qt_console_")
        pf.SESS_DIR = cls._td
        import flight_console as fc_mod
        cls._fc_mod = fc_mod
        cls._orig_starts = {
            c: c.start for c in (fc_mod.FrameSource, fc_mod.Poller, fc_mod.IrPoller, fc_mod.FlightPoller)
        }
        for c in cls._orig_starts:
            c.start = lambda self: None
        cls._orig_say = fc_mod.say
        fc_mod.say = lambda *a, **kw: None
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    @classmethod
    def tearDownClass(cls):
        if cls._fc_mod is not None and cls._orig_starts is not None:
            for c, fn in cls._orig_starts.items():
                c.start = fn
            cls._fc_mod.say = cls._orig_say
        if cls._orig_sess_dir is not None:
            pf.SESS_DIR = cls._orig_sess_dir
        if cls._td is not None:
            shutil.rmtree(cls._td, ignore_errors=True)

    def _make_win(self):
        win = self._fc_mod.Main()
        win.timer.stop()
        win.resize(1280, 800)
        win.st = {"vio_running": True, "sys": {"load": 2.0, "mem_mb": 1200, "temp_c": 52, "disk_free_gb": 12.0}}
        win.link.name = "cable"
        win.link.rtt = 0.005
        self.addCleanup(lambda: win.slog.f.close())
        return win

    def test_rt11_ingest_vio_json_resurrects_stale_fc_esc_temps_forever(self):
        """[P1 RT-11] offboard_node.py:119-134 + pos_supervisor.py:5012-5024:
        pos_supervisor sets top-level esc_max_c=None when fc.esc.age >= 5 s, but keeps stale
        fc.esc (age=120 s, temps_c=[108 C]) inside o['fc']['esc']. ingest_vio_json() ignores
        fc.esc['age'] and re-stamps 120 s-old overtemp data with fresh t_sample, defeating
        max_esc_age_s and triggering false ESC overtemp RTH forever!"""
        ex = oe.OffboardExecutive(config=oe.ExecConfig(esc_thermal_gate_enabled=True, max_esc_age_s=5.0))
        vj = {
            "t": time.time(),
            "source": "lidar",
            "q": 100,
            "lag_ms": 10.0,
            "esc_max_c": None,
            "esc_temps_c": None,
            "esc_edt_suspect": False,
            "fc": {
                "esc": {
                    "max_c": 108.0,
                    "temps_c": [108.0, 92.0, 88.0, 85.0],
                    "edt_suspect": False,
                    "age": 120.0,
                }
            },
        }
        onode.ingest_vio_json(ex, vj, t_sample=500.0)
        st = ex.status(500.0)
        self.assertIsNone(
            st["safety"]["esc_max_c"],
            "RT-11 stale ESC resurrection: 120 s-old fc.esc was re-stamped fresh -> esc_max_c=%r!"
            % (st["safety"]["esc_max_c"],),
        )

    def test_rt12_preflight_belly_check_accepts_new_ok_yaw_statuses(self):
        """[P2 RT-12] preflight.py:730 + belly_vel.py:467,505:
        BellyVel now emits 'ok yaw' and 'ok yaw hold' during yaw-turn continuity, but
        preflight.belly_check() hardcodes why in ('ok', 'ok ground') and falsely flags WARN!"""
        for why_s in ("ok", "ok ground", "ok yaw", "ok soft", "ok yaw hold"):
            chk = pf.belly_check({"belly": {"on": True, "why": why_s, "sent": 50}}, {})
            self.assertEqual(
                chk["level"], pf.OK,
                "RT-12 preflight.belly_check() flagged valid BellyVel why=%r as %s (%s)!"
                % (why_s, chk["level"], chk["detail"]),
            )

    def test_rt13a_flight_console_paint_topbar_handles_null_land_age(self):
        """[P1 RT-13a] flight_console.py:2154-2155:
        paint_topbar() runs `land.get('age', 99) < 3` without checking None or non-dict,
        crashing Qt paintEvent with TypeError when fc.land.age is None!"""
        from PyQt5 import QtCore, QtGui

        win = self._make_win()
        win.fl = {
            "running": True,
            "vio_px4": {
                "age": 0.1,
                "source": "lidar",
                "q": 100,
                "rate_hz": 10.0,
                "fc": {
                    "status": {"age": 0.1, "arming_state": 2, "nav_state": 2},
                    "land": {"age": None, "landed": False},
                },
            },
        }
        img = QtGui.QImage(1200, 80, QtGui.QImage.Format_ARGB32)
        painter = QtGui.QPainter(img)
        try:
            win.paint_topbar(painter, QtCore.QRect(0, 0, 1200, 80), win.stage)
        finally:
            painter.end()

    def test_rt13b_flight_console_holding_during_rth_shows_rth_reason(self):
        """[P2 RT-13b] flight_console.py:1416-1425:
        When state=='HOLDING' during active_mode=='rth' after a mission, stale mission.task_count>0
        hides ob['last_reason'] and misleads the pilot with 'HOLDING | corridor_m1 3/3 (rth_handoff)'!"""
        win = self._make_win()
        win.fl = {
            "running": True,
            "vio_px4": {"age": 0.1, "source": "lidar", "q": 100, "rate_hz": 10.0, "fc": {}},
            "offboard": {
                "age": 0.1,
                "state": "HOLDING",
                "active_mode": "rth",
                "dry_run": False,
                "last_reason": "VIO/supervisor lost during RTH > 2.0 s",
                "ready": {"ok": False, "failures": []},
                "mission": {"name": "corridor_m1", "task_idx": 2, "task_count": 3, "phase": "rth_handoff"},
                "rth": {"phase": "return", "home_dist_m": 4.2, "pad_locked": False, "landing_tier": None},
            },
        }
        win._update_fc_hud(win.fl["vio_px4"], True)
        txt = win.lbl["autonomy"].text()
        self.assertIn(
            "VIO/supervisor lost", txt,
            "RT-13b HOLDING during RTH hid last_reason behind stale mission task label: %r" % (txt,),
        )

    def test_rt13c_bench_ctl_checks_handles_malformed_vio_args_and_auto_map(self):
        """[P2 RT-13c] bench_ctl.py:1416-1429:
        checks() crashes with TypeError when .vio_args.json has t=None or .vio_px4.json has
        malformed auto_map fields (match_score='bad', active_map=123, or non-dict auto_map)."""
        orig = (
            bc.DATA, bc._static_info, bc.system, bc.read_json,
            bc.state_file, bc.agent_state, bc.cam_health, bc.wifi_addr,
        )
        try:
            bc.DATA = "/tmp"
            bc.wifi_addr = lambda: "10.43.0.1"
            bc._static_info = lambda units: {
                "usb": "8086:0ad", "img": "drone-ros:vio", "d430_speed": 5000,
                "units": {u: True for u in units}, "belly": False, "running": True,
            }
            bc.system = lambda: {"disk_free_gb": 10.0, "temp_c": 45.0, "load": 1.0}
            bc.agent_state = lambda: {"session": True, "errors": 0}
            bc.cam_health = lambda: {
                "pub_hz": 15.0, "stalls": 0, "usb": "3.2", "usb2_fallback": False,
                "initialised": True, "ov_alive": True,
            }
            bc.state_file = lambda name: (
                {"age": 0.1, "auto_map": {"status": "matched", "mode": "auto",
                                          "active_map": 123, "match_score": "bad", "updates": 1}}
                if name == ".vio_px4.json" else None
            )
            bc.read_json = lambda path: {"mode": "flight", "lidar": True, "supervisor": True, "t": None}
            res1 = bc.checks()
            self.assertIsInstance(res1, list)
            bc.read_json = lambda path: {"mode": "flight", "lidar": True, "supervisor": True, "t": time.time()}
            res2 = bc.checks()
            self.assertIsInstance(res2, list)
        finally:
            (
                bc.DATA, bc._static_info, bc.system, bc.read_json,
                bc.state_file, bc.agent_state, bc.cam_health, bc.wifi_addr,
            ) = orig

    def test_clean_json_contracts_imu_health_obstacle_offboard_pos_supervisor(self):
        """[CLEAN INVARIANT] Strict JSON schema & round-trip checks for imu_health, obstacle_px4,
        offboard_exec, and preflight.offboard_dds_check."""
        with tempfile.TemporaryDirectory() as td:
            # 1. imu_health atomic JSON is strict RFC-8259 (allow_nan=False) with all documented keys
            mon = ih.DualImuHealthMonitor()
            st_imu = mon.step(10.0)
            p_imu = os.path.join(td, ".imu_health.json")
            ih.write_state_atomic(st_imu, p_imu)
            with open(p_imu, "r") as fh:
                loaded_imu = json.load(fh)
            for k in (
                "timestamp_s", "vib_status", "icm_vib_m_s2", "bmi_vib_m_s2", "vib_ratio",
                "icm_clips", "gyro_diff_rads", "gyro_status", "impact_detected",
                "touchdown_impulse_m_s2", "recommend_action",
            ):
                self.assertIn(k, loaded_imu)
            # Re-serialize with allow_nan=False
            json.dumps(loaded_imu, allow_nan=False)

            # 2. obstacle_px4 write_state produces valid wall-clock 't', 72 bins, no fake 801 cm
            p_obs = os.path.join(td, ".obstacles.json")
            st_ob = {
                "t0": time.monotonic() - 1.0,
                "h_state": [], "h_lidar": [], "h_depth_in": [], "h_depth": [],
                "h_gaps": None, "prev_b64": None,
            }
            bins72 = [801] * 72
            obpx.write_state(p_obs, st_ob, bins72, True, True, max_cm=800)
            with open(p_obs, "r") as fh:
                loaded_obs = json.load(fh)
            self.assertIn("t", loaded_obs)
            self.assertEqual(len(loaded_obs["bins"]), 72)
            self.assertIsNone(loaded_obs["min_cm"])
            self.assertIsNone(loaded_obs["min_deg"])

            # 3. offboard_exec.status() round-trips cleanly through preflight.offboard_dds_check()
            ex = oe.OffboardExecutive()
            st_obf = ex.status(100.0)
            st_obf["age"] = 0.1
            chk = pf.offboard_dds_check({"offboard": st_obf})
            self.assertIn(chk["level"], (pf.OK, pf.INFO, pf.WARN))
            self.assertIn("landing_tier", st_obf["rth"])
            self.assertIn("ekf_vel_suspect", st_obf["safety"])
            self.assertIn("t", st_obf)


# =========================================================================
# WAVE-4 PHASE C: ADVERSARIAL RED-TEAM ROUND 3 (PROMOTED WAVE-4 ALGORITHMS)
# =========================================================================

class TestRT7Wave4HalfplaneQpAndSafetyShields(unittest.TestCase):
    """Red-Team Round 3 attacks on 2D CBF-QP & ORCA half-plane solver in
    mission_nav.py and rl_policy_np.py."""

    def test_rt3_01a_mission_nav_qp_and_cbf_do_not_fling_hover_in_narrow_corridor(self):
        """[P0 RT3-01a] mission_nav.py:1074 (_linear_program_3) + :1081-1112 (solve_2d_halfplane_qp):
        In any corridor narrower than 2 * hard_standoff (1.90 m, e.g. 1.40 m or 1.70 m hallway),
        opposite left/right CBF half-planes are infeasible and LP3 optimizes linearly with
        opt_dir=True along (-idy, idx), flinging a HOVERING drone (v_nom=(0,0)) straight forward
        at FULL vmax = 2.00 m/s!"""
        # 1. Direct QP: two opposite wall half-planes (vx >= +0.1, vx <= -0.1) with hover v_nom=(0,0)
        hps = [mnav.make_halfplane(1.0, 0.0, 0.1), mnav.make_halfplane(-1.0, 0.0, 0.1)]
        vx, vy, feas = mnav.solve_2d_halfplane_qp(0.0, 0.0, hps, 2.0)
        self.assertFalse(feas)
        self.assertLessEqual(
            math.hypot(vx, vy), 0.35,
            "RT3-01a mission_nav.solve_2d_halfplane_qp flung hover v_nom=(0,0) to (%.3f, %.3f) "
            "speed=%.3f m/s (vmax=2.0) between two opposite half-planes!" % (vx, vy, math.hypot(vx, vy)),
        )

        # 2. End-to-end CbfQpSafetyFilter: 1.40 m & 1.70 m hallways (exact +-90 deg & acute +-85/95 deg)
        cbf = mnav.CbfQpSafetyFilter()
        for k_r, k_l, d_r, d_l in (
            (18, 54, 70, 70), (18, 54, 85, 85), (18, 54, 40, 90),
            (17, 55, 70, 70), (17, 55, 65, 75), (19, 53, 70, 70),
        ):
            bins = [800] * 72
            bins[k_r] = d_r
            bins[k_l] = d_l
            v_out, emerg, unk, active = cbf.filter_vel_ned((0.0, 0.0, 0.0), 0.0, bins, 2.0)
            spd = math.hypot(float(v_out[0]), float(v_out[1]))
            self.assertLessEqual(
                spd, 0.50,
                "RT3-01a CbfQpSafetyFilter flung hovering drone in %d/%d cm corridor (bins %d/%d) to "
                "v_out=(%.3f, %.3f) speed=%.3f m/s!" % (d_r, d_l, k_r, k_l, v_out[0], v_out[1], spd),
            )

    def test_rt3_01b_rl_policy_qp_and_shield_do_not_fling_hover_in_narrow_corridor(self):
        """[P0 RT3-01b] rl_policy_np.py:479 (_linear_program_3) + :487-522 (solve_2d_halfplane_qp)
        + :687-689 (SafetyShield.filter_vel):
        Identical LP3 opt_dir=True corridor-fling bug in rl_policy_np.py: hovering inside a 1.40 m
        hallway (walls at +-84 deg = 0.70 m) flings the drone BACKWARD at -1.91 m/s even for
        v_nom=(0, 0) or slow forward v_nom=(+0.2, 0)!"""
        import rl_policy_np as rp

        hps = [rp.make_halfplane(1.0, 0.0, 0.1), rp.make_halfplane(-1.0, 0.0, 0.1)]
        vx, vy, feas = rp.solve_2d_halfplane_qp(0.0, 0.0, hps, 2.0)
        self.assertFalse(feas)
        self.assertLessEqual(
            math.hypot(vx, vy), 0.35,
            "RT3-01b rl_policy_np.solve_2d_halfplane_qp flung hover v_nom=(0,0) to (%.3f, %.3f) "
            "speed=%.3f m/s!" % (vx, vy, math.hypot(vx, vy)),
        )

        az = np.asarray(rp.LIDAR_AZ)
        idx_r = int(np.argmin(np.abs(az - math.pi / 2.0)))
        idx_l = int(np.argmin(np.abs(az + math.pi / 2.0)))
        lr = np.full(rp.N_LIDAR, 8.0, dtype=np.float32)
        lr[idx_r] = 0.70
        lr[idx_l] = 0.70
        sh = rp.SafetyShield(mode="cbf_qp")
        for v_in in ([0.0, 0.0], [0.2, 0.0]):
            v_out, _, _, _ = sh.filter_vel(np.array(v_in, np.float32), lidar_bins_m=lr, vmax=2.0)
            spd = math.hypot(float(v_out[0]), float(v_out[1]))
            self.assertLessEqual(
                spd, 0.50,
                "RT3-01b SafetyShield(cbf_qp) flung drone (v_in=%r) in 1.40 m corridor to "
                "v_out=(%.3f, %.3f) speed=%.3f m/s!" % (v_in, v_out[0], v_out[1], spd),
            )

    def test_rt3_02a_mission_nav_cbf_fails_safe_on_nan_yaw_and_zero_cm_contact(self):
        """[P0 RT3-02a] mission_nav.py:1221 (nan yaw bypass) + :1150 (r_arr > 0.05 skips 0 cm contact):
        (1) Non-finite yaw causes ux/uy=NaN, dropping all 72 half-planes and bypassing the shield
        at full v_nom=(1.0, 0.0) with emerg=False, active=False!
        (2) bins72=[0]*72 (0 cm contact) is skipped by (r_arr > 0.05), passing FULL v_nom=(1.0, 0.0)
        even while setting emerg=True!"""
        cbf = mnav.CbfQpSafetyFilter()
        v_nan, emerg_n, unk_n, act_n = cbf.filter_vel_ned((1.0, 0.0, 0.0), float("nan"), [200] * 72, 2.0)
        self.assertEqual(
            math.hypot(float(v_nan[0]), float(v_nan[1])), 0.0,
            "RT3-02a CbfQpSafetyFilter bypassed shield on yaw=NaN -> v_out=%r (emerg=%s, active=%s)!"
            % (v_nan, emerg_n, act_n),
        )

        v_zero, emerg_z, unk_z, act_z = cbf.filter_vel_ned((1.0, 0.0, 0.0), 0.0, [0] * 72, 2.0)
        self.assertLessEqual(
            math.hypot(float(v_zero[0]), float(v_zero[1])), 0.05,
            "RT3-02a CbfQpSafetyFilter passed full speed v_out=%r on 0 cm all-contact bins "
            "(emerg=%s, active=%s)!" % (v_zero, emerg_z, act_z),
        )

    def test_rt3_02b_rl_shield_cbf_qp_fails_safe_on_zero_m_contact(self):
        """[P1 RT3-02b] rl_policy_np.py:582 (_build_lines_from_rays):
        r_arr > 0.05 silently skips 0.0 m contact bins so SafetyShield(mode='cbf_qp') passes full
        v_nom=(1.0, 0.0) with active=False when min_range_m == 0.0 m!"""
        import rl_policy_np as rp

        sh = rp.SafetyShield(mode="cbf_qp")
        v_out, min_r, room, active = sh.filter_vel(
            np.array([1.0, 0.0], np.float32),
            lidar_bins_m=np.zeros(rp.N_LIDAR, dtype=np.float32),
            vmax=2.0,
        )
        self.assertEqual(min_r, 0.0)
        self.assertLessEqual(
            math.hypot(float(v_out[0]), float(v_out[1])), 0.05,
            "RT3-02b SafetyShield(cbf_qp) passed full speed v_out=%r on 0.0 m all-contact lidar "
            "(active=%s)!" % (v_out, active),
        )


class TestRT8Wave4NavRthAndDepthMemory(unittest.TestCase):
    """Red-Team Round 3 attacks on EgoBsplineOptimizer, rth.py yaw hysteresis,
    DepthObstacleMemory, ORCA, and LidarBystanderTracker."""

    def test_rt3_03a_ego_bspline_handles_nan_start_without_crash(self):
        """[P1 RT3-03a] mission_nav.py:1284,1373 (EgoBsplineOptimizer.optimize):
        Non-finite start_ne=(nan, 0.0) crashes with ValueError: cannot convert float NaN to integer."""
        grid = mnav.LocalOccupancyGrid(mnav.PlannerConfig())
        ego = mnav.EgoBsplineOptimizer()
        res = ego.optimize((float("nan"), 0.0), [(1.0, 0.0), (2.0, 0.0)], grid)
        self.assertIsInstance(res, dict)
        pts = np.asarray(res.get("pts", []), dtype=np.float64)
        self.assertTrue(pts.size == 0 or bool(np.all(np.isfinite(pts))))

    def test_rt3_03b_rth_yaw_hysteresis_handles_nonfinite_inputs(self):
        """[P1 RT3-03b] rth.py:802-817 (Return._yaw_cmd_with_hysteresis):
        Non-finite err or max_rate returns NaN, leaking NaN into PX4 offboard yaw_rate."""
        ret = rth.Return(heading=0.0, height=1.2)
        c1 = ret._yaw_cmd_with_hysteresis(float("nan"), 0.6)
        c2 = ret._yaw_cmd_with_hysteresis(0.5, float("nan"))
        self.assertTrue(math.isfinite(c1), "RT3-03b _yaw_cmd_with_hysteresis(nan, 0.6) returned %r!" % (c1,))
        self.assertTrue(math.isfinite(c2), "RT3-03b _yaw_cmd_with_hysteresis(0.5, nan) returned %r!" % (c2,))

    def test_rt3_03c_rl_depth_memory_handles_nan_pose_without_crash(self):
        """[P1 RT3-03c] rl_policy_np.py:887-919 (DepthObstacleMemory.update_bins72 / update_depth32):
        Non-finite drone pose pn/pe/yaw_ned crashes with ValueError: cannot convert float NaN to integer."""
        import rl_policy_np as rp

        dom = rp.DepthObstacleMemory()
        out_b = dom.update_bins72(1.0, float("nan"), 0.0, 0.0, 1.0, [150] * 72)
        self.assertEqual(len(out_b), 72)
        out_d = dom.update_depth32(1.1, float("nan"), 0.0, 0.0, 1.0, np.full(32, 1.5, dtype=np.float32))
        self.assertEqual(len(out_d), 2)
        proj = dom.project_bins72_cm(0.0, 0.0, float("nan"))
        self.assertEqual(len(proj), 72)

    def test_clean_orca_bystander_and_ego_bspline_edge_cases(self):
        """[CLEAN INVARIANT] OrcaDynamicFilter, LidarBystanderTracker, and EgoBsplineOptimizer
        handle empty, all-65535, all-0, NaN, clock-jump, dt=0, and 180 deg/s static-pillar yaw spin."""
        orca = mnav.OrcaDynamicFilter()
        self.assertEqual(orca.build_lines((0.0, 0.0), (0.5, 0.0), []), [])
        self.assertEqual(orca.build_lines((0.0, 0.0), (0.5, 0.0), [(float("nan"), 1.0, 0.0, 0.0, 0.5)]), [])
        self.assertEqual(len(orca.build_lines((0.0, 0.0), (0.5, 0.0), [(0.0, 0.0, 0.0, 0.0, 0.5)])), 1)

        bt = mnav.LidarBystanderTracker()
        self.assertEqual(bt.update(1.0, (0.0, 0.0), 0.0, [])[0], [])
        self.assertEqual(bt.update(1.0, (0.0, 0.0), 0.0, [65535] * 72)[0], [])
        self.assertEqual(bt.update(1.0, (0.0, 0.0), 0.0, [0] * 72)[0], [])
        self.assertEqual(bt.update(1.0, (float("nan"), 0.0), 0.0, [200] * 72)[0], [])
        self.assertEqual(bt.update(1.0, (0.0, 0.0), float("nan"), [200] * 72)[0], [])

        # Static world pillar at (2.5, 0) under rapid 180 deg/s yaw spin must spawn 0 false bystanders
        bt_spin = mnav.LidarBystanderTracker()
        for i in range(15):
            yaw = i * math.radians(18.0)
            b_spin = [65535] * 72
            idx = int(round(((-yaw) % (2.0 * math.pi)) / math.radians(5.0))) % 72
            b_spin[idx] = 250
            b_spin[(idx + 1) % 72] = 252
            obs, _ = bt_spin.update(1.0 + i * 0.1, (0.0, 0.0), yaw, b_spin)
            self.assertEqual(obs, [], "Static pillar spawned false moving bystander during yaw spin!")

        # EgoBsplineOptimizer valid-start edge cases (0/1/2-pt, duplicate, collinear, nan_wp, 1e-12, 1e8)
        grid = mnav.LocalOccupancyGrid(mnav.PlannerConfig())
        ego = mnav.EgoBsplineOptimizer()
        for wps in (
            [], [(0.0, 0.0)], [(3.0, 0.0)], [(0.0, 0.0), (0.0, 0.0)],
            [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)],
            [(1.0, 0.0), (float("nan"), 0.0), (3.0, 0.0)],
            [(1e-12, 0.0), (2e-12, 0.0)], [(1e8, 0.0), (2e8, 0.0)],
        ):
            r = ego.optimize((0.0, 0.0), wps, grid)
            self.assertTrue(bool(np.all(np.isfinite(r["pts"]))))

    def test_clean_rth_pi_branch_cut_yaw_hysteresis(self):
        """[CLEAN INVARIANT] rth.Return._yaw_cmd_with_hysteresis latches monotonic turn direction
        across +-180 deg jitter and releases only once |err| < 2.00 rad."""
        ret = rth.Return(heading=0.0, height=1.2)
        cmds = [
            ret._yaw_cmd_with_hysteresis(e, 0.6)
            for e in (math.pi - 0.02, -math.pi + 0.02, math.pi - 0.05, -math.pi + 0.05, -2.10)
        ]
        self.assertTrue(all(abs(c - 0.6) < 1e-9 for c in cmds), "Branch-cut flip: %r" % (cmds,))
        c_rel = ret._yaw_cmd_with_hysteresis(-1.5, 0.6)
        self.assertAlmostEqual(c_rel, -0.6, places=6)


class TestRT9Wave4ScanLocSupervisorAndLoopClose(unittest.TestCase):
    """Red-Team Round 3 attacks on scan_loc.py (BnB + GM ICP), pos_supervisor.py
    (Vector CUSUM + 3-Mode IMM + Dual-Tier AutoMap), fuse.py, lc.py, and sp_onnx.py."""

    @staticmethod
    def _make_l_map():
        pts_l = np.array(
            [[-3.0, -3.0 + i * 0.05] for i in range(120)]
            + [[-3.0 + i * 0.05, -3.0] for i in range(120)],
            dtype=np.float64,
        )
        return sl.GridMap.build(pts_l, res=0.1, min_hits=1), pts_l

    def test_rt3_04_fuse_robust_weight_handles_negative_and_nan_d2(self):
        """[P1 RT3-04] real/loopclose/fuse.py:139-151 (Fuser._robust_weight):
        huber crashes with ValueError on d2 < 0 (even -1e-12 roundoff) and returns NaN on d2=NaN;
        student_t returns negative -3.5 on d2=-5 and 1.0 on NaN; dcs returns 64.0 on d2=-5 and 1.0 on NaN!"""
        import types
        import fuse

        ns = types.SimpleNamespace(
            sigma_xy=0.25, sigma_z=0.35, sigma_yaw=0.1,
            q_xy=0.05, q_z=0.05, q_yaw=0.02,
            gate=18.5, kernel="student_t", nu=4.0, dcs_phi=2.0, huber_k=2.5,
            max_hist=200, pcm_reset=True,
        )
        for k in ("student_t", "dcs", "huber", "none"):
            fu = fuse.Fuser(ns, kernel=k)
            for d2 in (-1e-12, -5.0):
                w = fu._robust_weight(d2)
                self.assertTrue(
                    math.isfinite(w) and 0.0 <= w <= 1.0,
                    "RT3-04 fuse._robust_weight(%s, %r) returned out-of-range %r!" % (k, d2, w),
                )
            w_nan = fu._robust_weight(float("nan"))
            self.assertTrue(
                math.isfinite(w_nan) and w_nan == 0.0,
                "RT3-04 fuse._robust_weight(%s, NaN) returned %r (expected 0.0 reject)!" % (k, w_nan),
            )

    def test_rt3_05a_scan_loc_bnb_rejects_nan_and_nonpositive_ang_step(self):
        """[P1 RT3-05a] real/loopclose/scan_loc.py:658,745,764,773,779 (BnBPyramid & bnb_search_batched):
        (1) BnBPyramid(m, sigma=nan) creates an all-NaN pyramid (max(nan, 1e-6) == nan).
        (2) bnb_search_batched(xy=nan / yaw_deg=nan / ang_step_deg=nan) crashes with ValueError.
        (3) ang_step_deg <= 0 explodes to n_angles=10473 (~192 ms laptop / >1.3 s Jetson Nano stall)!"""
        m, pts_l = self._make_l_map()
        pyr_nan = sl.BnBPyramid(m, sigma=float("nan"))
        self.assertTrue(
            math.isfinite(pyr_nan.sigma) and int(np.isnan(pyr_nan.levels_flat[0]).sum()) == 0,
            "RT3-05a BnBPyramid(sigma=nan) leaked NaNs into pyramid levels_flat!",
        )

        pyr = sl.BnBPyramid(m)
        self.assertIsNone(sl.bnb_search_batched(pyr, pts_l[:80], (0, 0, 0), float("nan"), 30.0))
        self.assertIsNone(sl.bnb_search_batched(pyr, pts_l[:80], (0, 0, 0), 1.0, float("nan")))
        self.assertIsNone(sl.bnb_search_batched(pyr, pts_l[:80], (0, 0, 0), 1.0, 30.0, ang_step_deg=float("nan")))
        for bad_step in (0.0, -1.0):
            r = sl.bnb_search_batched(pyr, pts_l[:80], (0, 0, 0), 1.0, 30.0, ang_step_deg=bad_step)
            if r is not None:
                self.assertLessEqual(
                    r["n_angles"], 500,
                    "RT3-05a bnb_search_batched(ang_step_deg=%r) exploded to n_angles=%d (CPU stall)!"
                    % (bad_step, r["n_angles"]),
                )

    def test_rt3_05b_scan_loc_search_and_icp_reject_nonfinite_params(self):
        """[P2 RT3-05b] real/loopclose/scan_loc.py:907-909 (search) + :1242-1251,1370 (icp):
        search(xy/yaw_deg/step=nan) crashes with ValueError: arange: cannot compute length;
        icp(c=nan) leaks NaN lam/lxy and icp(sigma_r=nan) leaks NaN cov!"""
        m, pts_l = self._make_l_map()
        for kw in ({"xy": float("nan")}, {"yaw_deg": float("nan")}, {"step": float("nan")}):
            p, sc = sl.search(m, pts_l[:80], (0, 0, 0), **kw)
            self.assertEqual(sc, 0.0)
            self.assertTrue(bool(np.all(np.isfinite(p))))

        r_c = sl.icp(m, pts_l[:100], (0, 0, 0), kernel="gm", zhang_remap=True, c=float("nan"))
        if r_c is not None:
            self.assertTrue(
                bool(np.all(np.isfinite(r_c["lam"]))) and bool(np.all(np.isfinite(r_c["lxy"]))),
                "RT3-05b icp(c=nan) leaked NaN eigenvalues: lam=%r lxy=%r" % (r_c["lam"], r_c["lxy"]),
            )
        r_sr = sl.icp(m, pts_l[:100], (0, 0, 0), kernel="gm", zhang_remap=True, sigma_r=float("nan"))
        if r_sr is not None:
            self.assertTrue(
                bool(np.all(np.isfinite(r_sr["cov"]))),
                "RT3-05b icp(sigma_r=nan) leaked NaN covariance: cov=%r" % (r_sr["cov"],),
            )

    def test_rt3_05c_pos_supervisor_sota_metrics_handles_1d_scan(self):
        """[P2 RT3-05c] real/jetson/pos_supervisor.py:362 (_sota_scan_metrics):
        1D array L crashes with IndexError instead of returning empty-scan sentinel dict."""
        m, _ = self._make_l_map()
        res = ps._sota_scan_metrics(m, np.array([1.0, 2.0]), (0.0, 0.0, 0.0))
        self.assertEqual(res["n_L"], 0)

    def test_rt3_06_sp_onnx_post_handles_negative_nms_r(self):
        """[P2 RT3-06] real/loopclose/sp_onnx.py (post & sp_post_fast):
        nms_r < 0 crashes with ValueError: negative dimensions are not allowed."""
        import sp_onnx

        semi = np.zeros((65, 30, 40), dtype=np.float32)
        semi[0, :, :] = 10.0
        desc = np.ones((256, 30, 40), dtype=np.float32)
        for fn in (sp_onnx.post, sp_onnx.sp_post_fast):
            kps, sc, des = fn(semi, desc, nms_r=-1)
            self.assertEqual(kps.ndim, 2)
            self.assertEqual(des.shape[1], 256)

    def test_clean_wave4_supervisor_fdi_and_scan_loc_invariants(self):
        """[CLEAN INVARIANT] Vector CUSUM + 3-Mode IMM recovers after NaN burst and detects
        EKF velocity poison; GM ICP + zhang_remap preserves pure-circle RT-04 and empty-map safety."""
        s = ps.PositionSupervisor()
        for i in range(40):
            t = 1.0 + i * 0.05
            s.on_ekf_att(t, (1.0, 0.0, 0.0, 0.0))
            s.on_ekf_lpos(t, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0)
            s.on_vio_pose(t, (0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0), None, t, prealigned_ned=True, ext_quality=100)
        # Inject simultaneous NaNs into VIO, EKF vel, and EKF att
        s.on_ekf_att(3.05, (float("nan"), 0.0, 0.0, 0.0))
        s.on_ekf_lpos(3.05, 0.0, 0.0, -1.0, float("nan"), 0.0, 0.0)
        s.on_vio_pose(3.05, (float("nan"), 0.0, -1.0), (0.0, 0.0, 0.0, 1.0), None, 3.05, prealigned_ned=True, ext_quality=100)
        # Clean recovery + EKF poison ramp must still trigger fast
        for i in range(1, 21):
            t = 3.05 + i * 0.05
            s.on_ekf_att(t, (1.0, 0.0, 0.0, 0.0))
            s.on_ekf_lpos(t, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0)
            s.on_vio_pose(t, (0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0), None, t, prealigned_ned=True, ext_quality=100)
        det_t = None
        for i in range(1, 80):
            t = 4.05 + i * 0.05
            vx = min(1.5, i * 0.1)
            s.on_ekf_att(t, (1.0, 0.0, 0.0, 0.0))
            s.on_ekf_lpos(t, vx * i * 0.025, 0.0, -1.0, vx, 0.0, 0.0)
            s.on_vio_pose(t, (0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0), None, t, prealigned_ned=True, ext_quality=100)
            if t < s.ekf_vel_suspect_until and det_t is None:
                det_t = t - 4.05
        self.assertIsNotNone(det_t)
        self.assertLessEqual(det_t, 1.0)
        self.assertTrue(all(math.isfinite(x) for x in s.imm_mu))

        # Pure-circle RT-04 under GM ICP + zhang_remap=True: rank=2, u_perp=None
        pts_c = np.array(
            [[2.0 * math.cos(a), 2.0 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 360, endpoint=False)],
            dtype=np.float64,
        )
        m_c = sl.GridMap.build(pts_c, res=0.1, min_hits=1)
        rc = sl.icp(m_c, pts_c[::5], (0.05, -0.05, 0.2), kernel="gm", zhang_remap=True)
        self.assertIsNotNone(rc)
        self.assertEqual(rc["rank"], 2)
        self.assertIsNone(rc["u_perp"])
        # Empty map build & ICP return None cleanly
        m_emp = sl.GridMap.build(np.zeros((0, 2)), res=0.1, min_hits=2)
        self.assertIsNone(sl.icp(m_emp, pts_c[::5], (0, 0, 0), kernel="gm", zhang_remap=True))

    def test_clean_wave4_loopclose_lc_fuse_and_sp_onnx(self):
        """[CLEAN INVARIANT] lc.nn_match, lc.solve_pose_graph_4dof (100% false loops, NaN/OOB/1-node),
        fuse.Fuser.pcm_consistent_cluster (+-pi yaw wrap & 100% false), and sp_onnx post/sp_post_fast."""
        import lc
        import fuse
        import sp_onnx

        d_ok = np.random.RandomState(0).randn(20, 256).astype(np.float32)
        d_ok /= np.linalg.norm(d_ok, axis=1, keepdims=True)
        self.assertEqual(len(lc.nn_match(np.zeros((0, 256), np.float32), d_ok, 0.7)), 0)
        self.assertEqual(len(lc.nn_match(np.zeros((10, 256), np.float32), np.zeros((10, 256), np.float32), 0.7)), 0)
        d_nan = d_ok.copy()
        d_nan[0, 0] = np.nan
        self.assertEqual(len(lc.nn_match(d_nan, d_ok, 0.7)), 19)
        self.assertEqual(len(lc.nn_match(d_ok, d_ok, float("nan"))), 0)

        # Pose graph 100% random false loops rejected cleanly by PCM + GNC-TLS
        n = 10
        x0 = np.array([[i * 1.0, 0.0, 0.0, 0.0] for i in range(n)], dtype=np.float64)
        odo_dp = np.array([[1.0, 0.0, 0.0] for _ in range(n - 1)], dtype=np.float64)
        odo_dy = np.zeros(n - 1, dtype=np.float64)
        rng = np.random.RandomState(7)
        false_loops = [
            (i, j, rng.uniform(-20, 20, 3), float(rng.uniform(-3, 3)), 0.1, 0.05)
            for i, j in ((0, 5), (1, 6), (2, 7), (3, 8), (4, 9))
        ]
        X, inl = lc.solve_pose_graph_4dof(x0, odo_dp, odo_dy, np.full(n - 1, 0.05), np.full(n - 1, 0.02), false_loops)
        self.assertLess(float(np.max(np.abs(X - x0))), 1e-6)
        self.assertFalse(any(inl))

        # fuse.Fuser.pcm_consistent_cluster handles +-pi yaw wrap and rejects 100% false bursts
        def _rz(th):
            c, s = math.cos(th), math.sin(th)
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

        pend_pi = [
            (np.array([1.0, 0.0, 0.0]), _rz(0.0), np.array([2.0, 3.0, 0.0]), _rz(math.pi - 0.02), 50),
            (np.array([1.0, 0.0, 0.0]), _rz(0.0), np.array([2.02, 3.01, 0.0]), _rz(-math.pi + 0.02), 50),
            (np.array([1.0, 0.0, 0.0]), _rz(0.0), np.array([1.99, 2.98, 0.0]), _rz(math.pi - 0.01), 50),
        ]
        self.assertEqual(len(fuse.Fuser.pcm_consistent_cluster(pend_pi)), 3)
        pend_false = [
            (np.zeros(3), _rz(0.0), np.array([10.0, 0.0, 0.0]), _rz(0.0), 50),
            (np.zeros(3), _rz(0.0), np.array([-10.0, 15.0, 0.0]), _rz(1.5), 50),
            (np.zeros(3), _rz(0.0), np.array([0.0, -20.0, 0.0]), _rz(-2.0), 50),
        ]
        self.assertIsNone(fuse.Fuser.pcm_consistent_cluster(pend_false))

        # sp_onnx post / sp_post_fast edge cases
        semi_z = np.zeros((65, 30, 40), dtype=np.float32)
        semi_z[64, :, :] = 10.0
        semi_hi = np.zeros((65, 30, 40), dtype=np.float32)
        semi_hi[0, :, :] = 10.0
        desc = np.ones((256, 30, 40), dtype=np.float32)
        for fn in (sp_onnx.post, sp_onnx.sp_post_fast):
            self.assertEqual(fn(semi_z, desc)[0].shape, (0, 2))
            self.assertEqual(fn(semi_hi, desc, max_kp=0)[0].shape, (0, 2))
            self.assertEqual(fn(semi_hi, desc, border=500)[0].shape, (0, 2))
            self.assertEqual(fn(np.full_like(semi_z, np.nan), desc)[0].shape, (0, 2))
            k_z, _, d_z = fn(semi_hi, np.zeros_like(desc))
            self.assertEqual(int(np.isnan(d_z).sum()), 0)


class TestRT10Wave4VisionIrAndReports(unittest.TestCase):
    """Red-Team Round 3 clean-invariant checks on belly_flow.py, pad.py, rs_ir_pub.py,
    and Track 5 preflight/report guards."""

    def test_clean_wave4_belly_flow_pad_and_rs_ir_pub(self):
        """[CLEAN INVARIANT] belly_flow (specular_mask + Tracker), pad.py (fractal/fisheye/decoys),
        and rs_ir_pub (ToneMapper empty-ring all-255 + AutoExposure grad_score=NaN) hold cleanly."""
        import threading
        import types
        import cv2
        import belly_flow
        import pad
        import rs_ir_pub

        # 1. belly_flow: all-255, all-0, 4x4, 0x0, non-contiguous, d_yaw=NaN/Inf, recovery
        for im in (
            np.full((240, 320), 255, dtype=np.uint8),
            np.zeros((240, 320), dtype=np.uint8),
            np.full((4, 4), 255, dtype=np.uint8),
            np.zeros((0, 0), dtype=np.uint8),
            np.full((480, 640), 255, dtype=np.uint8)[::2, ::2],
        ):
            bm = np.full(im.shape, 255, dtype=np.uint8)
            m_out, _, _ = belly_flow.specular_mask(im, bm)
            self.assertEqual(m_out.shape, im.shape)
        tex = np.full((240, 320), 80, dtype=np.uint8)
        rng = np.random.RandomState(42)
        for _ in range(180):
            cv2.circle(tex, (int(rng.randint(20, 300)), int(rng.randint(20, 220))),
                       int(rng.randint(3, 10)), int(rng.randint(150, 230)), -1)
            cv2.rectangle(tex, (int(rng.randint(20, 290)), int(rng.randint(20, 210))),
                          (int(rng.randint(25, 305)), int(rng.randint(25, 225))), int(rng.randint(20, 60)), 2)
        tr = belly_flow.Tracker(320, 240)
        tr.step(tex, 0.0)
        r_nan = tr.step(np.roll(tex, 3, axis=1), 0.033, d_yaw=float("nan"))
        self.assertGreater(r_nan[3], 20)
        self.assertTrue(all(math.isfinite(x) for x in r_nan[:3]))
        tr.step(np.full((240, 320), 255, dtype=np.uint8), 0.066)
        tr.step(tex, 0.100)
        r_rec = tr.step(np.roll(tex, 3, axis=1), 0.133)
        self.assertGreater(r_rec[3], 20)

        # 2. pad.py: fractal=True/False, pinhole=True/False on degenerate frames + 80 random-square decoys
        R_eye = np.eye(3, dtype=np.float64)
        for fractal in (False, True):
            det = pad.Detector(size="A3", pinhole=True, fractal=fractal, refine_edges=True)
            for im in (
                np.full((240, 320), 255, dtype=np.uint8),
                np.zeros((240, 320), dtype=np.uint8),
                np.full((4, 4), 128, dtype=np.uint8),
                np.zeros((0, 0), dtype=np.uint8),
                tex[::2, ::2],
            ):
                self.assertIsNone(det.update(im, 1.2, R_eye, 1.0))
            self.assertIsNone(det.update(tex, float("nan"), R_eye, 1.1))
            for seed in range(20):
                d_im = np.full((240, 320), 220, dtype=np.uint8)
                rg = np.random.RandomState(seed + 500)
                for ox, oy in ((30, 30), (140, 30), (30, 130), (140, 130)):
                    cv2.rectangle(d_im, (ox, oy), (ox + 60, oy + 60), 15, -1)
                    for bi in range(1, 5):
                        for bj in range(1, 5):
                            cv2.rectangle(d_im, (ox + bi * 10, oy + bj * 10),
                                          (ox + (bi + 1) * 10, oy + (bj + 1) * 10),
                                          230 if rg.rand() > 0.5 else 15, -1)
                self.assertIsNone(det.update(d_im, 1.2, R_eye, 2.0 + seed * 0.1))

        # 3. rs_ir_pub: ToneMapper empty-ring all-255, all-0, 4x4, 0x0, non-contiguous + glare_thr=NaN guard
        lut = np.arange(256, dtype=np.uint8)
        tm = rs_ir_pub.ToneMapper()
        for im in (
            np.full((240, 424), 255, dtype=np.uint8),
            np.zeros((240, 424), dtype=np.uint8),
            np.full((4, 4), 255, dtype=np.uint8),
            np.zeros((0, 0), dtype=np.uint8),
            np.full((480, 848), 255, dtype=np.uint8)[::2, ::2],
        ):
            out = tm.process(im, lut)
            self.assertEqual(out.shape, im.shape)
            self.assertEqual(out.dtype, np.uint8)
        with self.assertRaises(ValueError):
            rs_ir_pub.ToneMapper(glare_thr=float("nan"))

        # AutoExposure safely ignores grad_score=NaN/Inf/neg
        ns = types.SimpleNamespace(
            ae_exp_min=50.0, ae_exp_max=15000.0, ae_exp_knee=6000.0,
            ae_gain_base=16.0, ae_gain_max=248.0,
            ae_target=80.0, ae_kp=0.5, ae_sat_max=0.05, ae_sat_lo=0.01,
            ae_grad_w=0.25, ae_rate=5.0, ae_deadband=4.0, ae_max_step=0.35,
        )
        ae = rs_ir_pub.AutoExposure(ns, lambda: types.SimpleNamespace(set_option=lambda k, v: None), threading.Lock())
        try:
            ae._stop = True
            ae.ev.set()
            ae._thread.join(timeout=1.0)
            ae.t_cmd = -10.0
            ae.update(60.0, 0.0, 2000.0, 16.0, grad_score=float("nan"))
            self.assertTrue(math.isfinite(ae._grad_boost))
            ae.t_cmd = -10.0
            ae.update(60.0, 0.0, 2000.0, 16.0, grad_score=float("inf"))
            self.assertTrue(math.isfinite(ae._grad_boost))
        finally:
            ae._stop = True
            ae.ev.set()
            ae._thread.join(timeout=1.0)

    def test_clean_wave4_track5_preflight_fft_guard(self):
        """[CLEAN INVARIANT] Track 5 flight_report.find_issues & format_report + preflight
        IMU_GYRO_FFT_EN / dual-IMU vib ratio / battery R_int handle missing/zero/NaN cleanly."""
        import flight_report as fr

        self.assertIn("IMU_GYRO_FFT_EN", pf._fc_check_param_names((1, 18)))
        self.assertIn("IMU_GYRO_DNF_EN", pf._fc_check_param_names((1, 18)))
        # flight_report.find_issues warns when FFT notch is OFF and stays clean on NaN/0 dual-IMU + battery
        rep_off = {
            "file": "synth.ulg",
            "duration_s": 60.0,
            "airborne_s": 40.0,
            "nav_states": ["POSCTL"],
            "dropouts": {"count": 0, "total_ms": 0},
            "params": {"IMU_GYRO_FFT_EN": 0, "IMU_GYRO_DNF_EN": 1},
            "imu": {
                "imu0": {"label": "ICM42688P", "accel_vib_m_s2": 0.0, "gyro_vib_rad_s": 0.0},
                "imu1": {"label": "BMI270", "accel_vib_m_s2": 0.0, "gyro_vib_rad_s": 0.0},
                "accel_vib_ratio_0_1": None,
                "gyro_vib_ratio_0_1": None,
            },
            "battery": {"min_v": 22.8, "r_int_ohm": None, "r_int_per_cell_mohm": None},
        }
        issues_off = fr.build_findings(rep_off)
        self.assertTrue(
            any("IMU_GYRO_FFT_EN" in str(x) for x in issues_off),
            "Track-5 flight_report.build_findings did not warn on IMU_GYRO_FFT_EN=0: %r" % (issues_off,),
        )
        rep_off["findings"] = issues_off
        txt = fr.format_report(rep_off)
        self.assertIn("synth.ulg", txt)


# =========================================================================
# WAVE-5 PHASE B: ADVERSARIAL RED-TEAM ROUND 4 (PROMOTED WAVE-5 ALGORITHMS)
# =========================================================================

class TestRT11Wave5NavSubmapsAndSlz(unittest.TestCase):
    """Red-Team Round 4 attacks on Wave-5 mission_nav (#265), scan_loc BnBPyramidU8 (#262),
    and landing_vision SafeLandingZoneScorer / MultiFrameSlzMap (#258)."""

    def test_rt4_01a_plan_astar_start_escape_does_not_jump_sealed_diagonal_wall(self):
        """[P1 RT4-01a] real/jetson/mission_nav.py:780-788 (LocalOccupancyGrid.plan_astar):
        Start-escape ray check uses steps_e = max(|di|, |dj|) without checking orthogonal corner
        neighbors (prev_i, ej) / (ei, prev_j) on diagonal steps, jumping straight through sealed
        1-cell diagonal walls (dr+dc==1 cornered dead-end, |dr|+|dc|==1 box, |dr|+|dc|==3 diamond)!"""
        cfg = mnav.PlannerConfig()

        # 1. Cornered between infinite 45-deg 1-cell wall dr+dc==1 and back wall dr+dc==-5
        gw = mnav.LocalOccupancyGrid(cfg)
        r0, c0 = gw.world_to_cell(0.0, 0.0)
        for k in range(-40, 41):
            for off in (1, -5):
                rr, cc = r0 + k, c0 + off - k
                if 0 <= rr < gw.n_cells and 0 <= cc < gw.n_cells:
                    gw.occ[rr, cc] = cfg.occ_max
        gw._dirty = True
        gw.rebuild_inflation()
        p_wall = gw.plan_astar((0.0, 0.0), (3.0, 3.0))
        self.assertIsNone(
            p_wall,
            "RT4-01a plan_astar jumped straight through infinite 45-deg 1-cell wall dr+dc==1 -> %r!"
            % (p_wall,),
        )

        # 2. Sealed 1-cell 4-connected box |dr|+|dc|==1 around start
        g1 = mnav.LocalOccupancyGrid(cfg)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            g1.occ[r0 + dr, c0 + dc] = cfg.occ_max
        g1._dirty = True
        g1.rebuild_inflation()
        p_box = g1.plan_astar((0.0, 0.0), (3.0, 3.0))
        self.assertIsNone(
            p_box,
            "RT4-01a plan_astar jumped out of sealed 1-cell 4-connected box |dr|+|dc|==1 -> %r!"
            % (p_box,),
        )

        # 3. Sealed 1-cell odd diamond |dr|+|dc|==3 around start
        g3 = mnav.LocalOccupancyGrid(cfg)
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                if abs(dr) + abs(dc) == 3:
                    g3.occ[r0 + dr, c0 + dc] = cfg.occ_max
        g3._dirty = True
        g3.rebuild_inflation()
        p_dia = g3.plan_astar((0.0, 0.0), (3.0, 3.0))
        self.assertIsNone(
            p_dia,
            "RT4-01a plan_astar jumped out of sealed 1-cell diagonal diamond |dr|+|dc|==3 -> %r!"
            % (p_dia,),
        )

    def test_rt4_01b_mission_nav_blocked_yaw_carve_no_180deg_limit_cycle(self):
        """[P2 RT4-01b] real/jetson/mission_nav.py:2408-2411,2933-2936 (MissionNav blocked yaw-carve):
        phase='blocked' uses memoryless _yaw_rate_cmd without +-180 deg hysteresis; when the blocked
        goal sits 180 deg behind the drone with +-0.02 rad IMU yaw jitter, yaw_rate flip-flops
        11 times in 3.0 s (+0.314 <-> -0.061 rad/s) instead of turning monotonically to carve."""
        mission = {
            "name": "test_blk_180",
            "defaults": {"blocked_timeout_s": 3.5, "abort_policy": "rth"},
            "tasks": [{"type": "goto", "n": -5.0, "e": 0.0, "agl": 1.05}],
        }
        mn = mnav.MissionNav(mission)
        yaw_rates = []
        for i in range(60):  # 3.0 s @ 20 Hz
            t = 1.0 + i * 0.05
            yaw_j = 0.02 if ((i // 5) % 2 == 0) else -0.02
            obs = {
                "t": t, "pos_ned": [0.0, 0.0, -1.05], "vel_ned": [0.0, 0.0, 0.0],
                "yaw": yaw_j, "h": 1.05,
                "bins": [120] * 72,
                "home": {"valid": True, "n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0},
            }
            cmd = mn.step_exec(obs)
            if mn.phase == "blocked":
                yaw_rates.append(float(cmd.get("yaw_rate", 0.0)))
        self.assertGreaterEqual(len(yaw_rates), 40)
        sign_flips = sum(1 for a, b in zip(yaw_rates, yaw_rates[1:]) if a * b < -1e-4)
        self.assertEqual(
            sign_flips, 0,
            "RT4-01b MissionNav phase='blocked' flip-flopped yaw_rate %d times across +-180 deg: %r"
            % (sign_flips, [round(x, 3) for x in yaw_rates[:16]]),
        )

    def test_rt4_02_scan_loc_bnb_search_batched_handles_u8_pyramid_scale(self):
        """[P1 RT4-02] real/loopclose/scan_loc.py:745-815,1724-1775 (BnBPyramidU8 x bnb_search_batched):
        BnBPyramidU8 shares BnBPyramid's exact duck-typed API, but bnb_search_batched fails to scale
        floor_score and output score by 255.0 -> accepts a 1/80-pt (1.25%) garbage scan at
        min_score_frac=0.35 as matched=True with score=3.1875 (and score=255.0 on real matches)!"""
        pts_l = np.array(
            [[-3.0, -3.0 + i * 0.05] for i in range(120)]
            + [[-3.0 + i * 0.05, -3.0] for i in range(120)],
            dtype=np.float64,
        )
        m = sl.GridMap.build(pts_l, res=0.1, min_hits=1)
        pyr_u8 = sl.BnBPyramidU8(m, sigma=0.22, max_depth=4)

        # 1/80-pt garbage scan (1.25% real overlap) MUST be rejected when min_score_frac=0.35
        pts_garbage = np.full((80, 2), 20.0, dtype=np.float64)
        pts_garbage[0] = [-3.0, -3.0]
        r_bad = sl.bnb_search_batched(pyr_u8, pts_garbage, (0.0, 0.0, 0.0), xy=1.0, yaw_deg=30.0, min_score_frac=0.35)
        self.assertIsNotNone(r_bad)
        self.assertFalse(
            r_bad["matched"],
            "RT4-02 bnb_search_batched(BnBPyramidU8) falsely matched 1/80-pt garbage scan: score=%.4f!"
            % (r_bad["score"],),
        )

        # Real matching scan MUST return normalized score in [0.0, 1.0], NOT 255.0!
        r_ok = sl.bnb_search_batched(pyr_u8, pts_l[:80], (0.0, 0.0, 0.0), xy=1.0, yaw_deg=30.0, min_score_frac=0.35)
        self.assertIsNotNone(r_ok)
        self.assertTrue(r_ok["matched"])
        self.assertLessEqual(
            r_ok["score"], 1.001,
            "RT4-02 bnb_search_batched(BnBPyramidU8) returned unnormalized score=%.2f (> 1.0)!"
            % (r_ok["score"],),
        )

    def test_rt4_04_landing_vision_slz_no_warnings_on_zero_intrinsics_or_huge_xy(self):
        """[P2 RT4-04] real/jetson/landing_vision.py:202-217,654-656 (_D430SlzProjector & build_cell_grid):
        fx=0 / fy=0 / baseline_m=0 emits RuntimeWarning (divide by zero / invalid divide) instead
        of clamping/rejecting cleanly; x_c=1e300 emits RuntimeWarning: overflow encountered in cast."""
        import warnings
        import landing_vision as lv

        flat_u16 = np.full((240, 320), 2000, dtype=np.uint16)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            r1 = lv.SafeLandingZoneScorer(fx=0.0).score(flat_u16, 1.5, 0.0, 0.0, 2.5, 0.0)
            r2 = lv.MultiFrameSlzMap(fx=0.0).update(flat_u16, 1.5, 0.0, 0.0, (0.0, 0.0))
            r3 = lv.SafeLandingZoneScorer().score(flat_u16, 1.5, 0.0, 0.0, 1e300, 0.0)
        rw = [str(x.message) for x in w if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(r1["status"], "UNKNOWN")
        self.assertFalse(r2)
        self.assertEqual(r3["status"], "UNKNOWN")
        self.assertEqual(
            rw, [],
            "RT4-04 landing_vision emitted %d RuntimeWarning(s) on fx=0 / x_c=1e300: %r"
            % (len(rw), rw[:3]),
        )


class TestRT12Wave5ReportsAndCleanInvariants(unittest.TestCase):
    """Red-Team Round 4 attacks on flight_report.py / px4_log_metrics.py Wave-5 BLDC/Goertzel
    helpers (#264) plus Round-4 clean-invariant locks across all 5 Wave-5 modules."""

    def test_rt4_03a_bldc_prop_slip_report_helpers_handle_malformed_ulog_dicts(self):
        """[P1 RT4-03a] flight_report.py:78-149 & px4_log_metrics.py:78-149 (_run_bldc_prop_slip):
        (1) Truncated esc_rpm / mot control / bat voltage_v arrays crash with ValueError/IndexError.
        (2) Float NaN in esc_online_flags emits RuntimeWarning and casts NaN->-2^63, triggering
            4 spurious FALSE esc_link_loss faults on healthy motors!
        (3) Unsorted esc['timestamp'] silently returns {} instead of sorting like mot/bat."""
        import warnings
        import flight_report as fr
        import px4_log_metrics as plm

        t_us = np.arange(100, dtype=np.float64) * 20000.0 + 1e6
        mot_ok = {
            "timestamp": t_us,
            "control[0]": np.full(100, 0.5), "control[1]": np.full(100, 0.5),
            "control[2]": np.full(100, 0.5), "control[3]": np.full(100, 0.5),
        }
        bat_ok = {"timestamp": t_us, "voltage_v": np.full(100, 24.0)}
        esc_ok = {
            "timestamp": t_us,
            "esc[0].esc_rpm": np.full(100, 8887.0), "esc[1].esc_rpm": np.full(100, 8887.0),
            "esc[2].esc_rpm": np.full(100, 8887.0), "esc[3].esc_rpm": np.full(100, 8887.0),
        }
        esc_trunc = dict(esc_ok)
        esc_trunc["esc[0].esc_rpm"] = np.full(10, 8887.0)
        mot_trunc = dict(mot_ok)
        mot_trunc["control[0]"] = np.full(10, 0.5)
        bat_trunc = {"timestamp": t_us, "voltage_v": np.full(10, 24.0)}
        esc_onl_nan = dict(esc_ok)
        esc_onl_nan["esc_online_flags"] = np.full(100, np.nan)
        esc_rev = dict(esc_ok)
        esc_rev["timestamp"] = t_us[::-1].copy()

        for mod_name, mod in (("flight_report", fr), ("px4_log_metrics", plm)):
            self.assertIsInstance(mod._run_bldc_prop_slip(esc_trunc, mot_ok, bat_ok), dict)
            self.assertIsInstance(mod._run_bldc_prop_slip(esc_ok, mot_trunc, bat_ok), dict)
            self.assertIsInstance(mod._run_bldc_prop_slip(esc_ok, mot_ok, bat_trunc), dict)

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", RuntimeWarning)
                res_nan = mod._run_bldc_prop_slip(esc_onl_nan, mot_ok, bat_ok)
            rw = [str(x.message) for x in w if issubclass(x.category, RuntimeWarning)]
            self.assertEqual(
                rw, [],
                "RT4-03a %s._run_bldc_prop_slip emitted RuntimeWarning on NaN esc_online_flags: %r"
                % (mod_name, rw),
            )
            self.assertEqual(
                res_nan.get("link_loss_motors", []), [],
                "RT4-03a %s._run_bldc_prop_slip raised false esc_link_loss on NaN online_flags: %r"
                % (mod_name, res_nan),
            )

            res_rev = mod._run_bldc_prop_slip(esc_rev, mot_ok, bat_ok)
            self.assertEqual(
                res_rev.get("status"), "ok",
                "RT4-03a %s._run_bldc_prop_slip dropped valid flight with unsorted esc timestamps: %r"
                % (mod_name, res_rev),
            )

    def test_rt4_03b_goertzel_report_helpers_handle_malformed_ulog_dicts(self):
        """[P1 RT4-03b] flight_report.py:152-187 & px4_log_metrics.py:152-187 (_run_goertzel_resonance):
        (1) Truncated av['xyz[0]'] or mot['control[k]'] crashes with IndexError / ValueError.
        (2) Unsorted av['timestamp'] silently returns {} instead of sorting before analysis."""
        import flight_report as fr
        import px4_log_metrics as plm

        av_t = np.arange(200, dtype=np.float64) * 10000.0 + 1e6
        av_trunc = {"timestamp": av_t, "xyz[0]": np.zeros(50), "xyz[1]": np.zeros(200)}
        av_ok = {
            "timestamp": av_t,
            "xyz[0]": 0.30 * np.sin(2.0 * math.pi * 41.0 * av_t * 1e-6),
            "xyz[1]": np.zeros(200),
        }
        mot_trunc = {
            "timestamp": av_t,
            "control[0]": np.full(10, 0.5), "control[1]": np.full(200, 0.5),
            "control[2]": np.full(200, 0.5), "control[3]": np.full(200, 0.5),
        }
        av_rev = dict(av_ok)
        av_rev["timestamp"] = av_t[::-1].copy()

        for mod_name, mod in (("flight_report", fr), ("px4_log_metrics", plm)):
            self.assertIsInstance(mod._run_goertzel_resonance(av_trunc, air=[(0.0, 10.0)]), dict)
            self.assertIsInstance(mod._run_goertzel_resonance(av_ok, mot=mot_trunc), dict)
            res_rev = mod._run_goertzel_resonance(av_rev, air=[(0.0, 10.0)])
            self.assertGreater(
                res_rev.get("n_blocks", 0), 0,
                "RT4-03b %s._run_goertzel_resonance dropped valid flight with unsorted av timestamps: %r"
                % (mod_name, res_rev),
            )

    def test_clean_wave5_imu_health_bldc_and_goertzel_adversarial(self):
        """[CLEAN INVARIANT] imu_health.BldcPropSlipMonitor & GoertzelResonanceMonitor handle
        extreme constructor params, uint32 wrap, ESC reboot 100->0, NaN/Inf bursts + recovery,
        non-monotonic timestamps, and strict RFC-8259 JSON with zero warnings."""
        for kw in (
            dict(n_motors=0), dict(n_motors=-1), dict(n_motors=1),
            dict(tau_up=0.0), dict(sigma_rpm=0.0), dict(sigma_rpm=float("nan")), dict(beta=0.0),
        ):
            m = ih.BldcPropSlipMonitor(**kw)
            m.update(1.0, [0.5], 24.0, [5000.0])
            json.dumps(m.summary(), allow_nan=False)

        # uint32 wrap + ESC reboot 100->0 must produce 0 false faults
        m_w = ih.BldcPropSlipMonitor(n_motors=4)
        nom = m_w.predict_rpm(0.5, 24.0)
        for i in range(60):
            if i == 20:
                ec = [2 ** 32 - 2, 100, 0, 0]
            elif i == 21:
                ec = [2 ** 32 - 1, 100, 0, 0]
            elif i == 22:
                ec = [0, 0, 0, 0]  # uint32 wrap on M0 + reboot drop 100->0 on M1
            else:
                ec = [0, 0, 0, 0] if i > 22 else [0, 100, 0, 0]
            self.assertEqual(m_w.update(1.0 + i * 0.02, [0.5] * 4, 24.0, [nom] * 4, err_count=ec, online_flags=[1] * 4), [])
        self.assertEqual(m_w.summary()["status"], "ok")

        # Single NaN burst followed by real +1000 RPM prop slip must still detect fault
        m_r = ih.BldcPropSlipMonitor(n_motors=4)
        for i in range(30):
            m_r.update(1.0 + i * 0.02, [0.5] * 4, 24.0, [nom] * 4, err_count=[0] * 4, online_flags=[1] * 4)
        m_r.update(1.62, [float("nan")] * 4, float("nan"), [float("nan")] * 4, err_count=[float("nan")] * 4)
        evs = []
        for i in range(75):
            evs.extend(m_r.update(1.64 + i * 0.02, [0.5] * 4, 24.0, [nom + 1000.0, nom, nom, nom], err_count=[0] * 4, online_flags=[1] * 4))
        self.assertTrue(any(e["kind"] == "prop_slip" for e in evs))
        json.dumps(m_r.summary(), allow_nan=False)

        # Goertzel extreme params + single NaN burst -> subsequent real 41 Hz resonance detected
        for kw in (
            dict(fs_hz=0.0), dict(fs_hz=float("nan")), dict(block_n=0), dict(block_n=1),
            dict(hop=0), dict(hop=-4), dict(band_hz=(50.0, 30.0)), dict(sk_win=0),
        ):
            g = ih.GoertzelResonanceMonitor(**kw)
            g.update(0.01, 0.1, 0.1)
            json.dumps(g.summary(), allow_nan=False)

        g_r = ih.GoertzelResonanceMonitor(fs_hz=100.0)
        for i in range(150):
            t = i * 0.01
            g_r.update(t, 0.01 * math.sin(2.0 * math.pi * 5.0 * t), 0.01)
        g_r.update(1.50, float("nan"), float("inf"))
        det = False
        for i in range(300):
            t = 1.51 + i * 0.01
            st = g_r.update(t, 0.30 * math.sin(2.0 * math.pi * 41.0 * t), 0.01)
            if st and st.get("resonance_detected"):
                det = True
        self.assertTrue(det)
        json.dumps(g_r.summary(), allow_nan=False)

    def test_clean_wave5_landing_vision_slz_overhangs_and_multiframe(self):
        """[CLEAN INVARIANT] SafeLandingZoneScorer & MultiFrameSlzMap catch solid 0.65 m tabletop
        overhangs (8-50 cm edge overlap) and 8 cm floating bars, and fail closed with strict JSON
        on NaN/Inf/all-hazard/degenerate inputs."""
        import landing_vision as lv

        sc = lv.SafeLandingZoneScorer()
        H, W = 240, 320
        u_g, v_g = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        fx = sc.proj.fx * (W / 640.0)
        fy = sc.proj.fy * (H / 480.0)
        cx = sc.proj.cx * (W / 640.0)
        cy = sc.proj.cy * (H / 480.0)
        x_n = (u_g - cx) / fx
        y_n = (v_g - cy) / fy
        R = lv.d430_level_frame_basis(0.0, 0.0, 11.5)
        dx_l = R[0, 0] * x_n + R[0, 1] * y_n + R[0, 2]
        dy_l = R[1, 0] * x_n + R[1, 1] * y_n + R[1, 2]
        dz_l = R[2, 0] * x_n + R[2, 1] * y_n + R[2, 2]
        hagl = 1.5
        z_cam = hagl - sc.proj.cam_dz
        valid_ray = dz_l < -0.05
        z_flat = np.where(valid_ray, -z_cam / np.where(valid_ray, dz_l, -1.0), 0.0)

        r_fl = sc.score(z_flat.astype(np.float32), hagl, 0.0, 0.0, 2.5, 0.0)
        self.assertEqual(r_fl["status"], "SAFE")
        json.dumps(r_fl, allow_nan=False)

        # Solid 0.65 m tabletop overhangs at x >= 2.92..2.50 m inside [2.0, 3.0] footprint -> ALL UNSAFE
        z_top = np.where(valid_ray, -(z_cam - 0.65) / np.where(valid_ray, dz_l, -1.0), 0.0)
        X_top = sc.proj.cam_dx + z_top * dx_l
        Y_top = z_top * dy_l
        for x_edge in (2.92, 2.75, 2.50):
            hit = valid_ray & (X_top >= x_edge) & (X_top <= 3.8) & (np.abs(Y_top) <= 0.6)
            r_ov = sc.score(np.where(hit, z_top, z_flat).astype(np.float32), hagl, 0.0, 0.0, 2.5, 0.0)
            self.assertEqual(r_ov["status"], "UNSAFE", "Missed overhang x>=%.2f: %r" % (x_edge, r_ov))
            json.dumps(r_ov, allow_nan=False)

        # MultiFrameSlzMap degenerate / Inf / NaN / 0-radius / all-hazard guards
        mf = lv.MultiFrameSlzMap()
        self.assertIsNone(mf.find_best_safe_spot((0.0, 0.0), search_radius_m=0.0))
        self.assertIsNone(mf.find_best_safe_spot((0.0, 0.0), search_radius_m=float("nan")))
        self.assertIsNone(mf.find_best_safe_spot((0.0, 0.0), stride_cells=0))
        self.assertFalse(mf.update(np.full((240, 320), np.inf, np.float32), 1.5, 0.0, 0.0, (0.0, 0.0)))
        self.assertFalse(mf.update(z_flat.astype(np.float32), 1.5, 0.0, 0.0, (float("nan"), 0.0)))
        # Non-finite/negative drift_var_add must sanitize safely (zero NaNs in map arrays)
        mf.update(z_flat.astype(np.float32), 1.5, 0.0, 0.0, (0.0, 0.0), drift_var_add=float("nan"))
        mf.update(z_flat.astype(np.float32), 1.5, 0.0, 0.0, (0.0, 0.0), drift_var_add=-10.0)
        self.assertEqual(int(np.isnan(mf.z_var).sum()), 0)
        self.assertEqual(int(np.isnan(mf.z_mean).sum()), 0)
        json.dumps(mf.score_spot(float("nan"), 0.0), allow_nan=False)

    def test_clean_wave5_scan_loc_u8_submap_and_mission_nav_fov_walker(self):
        """[CLEAN INVARIANT] BnBPyramidU8 + bnb_u8_search + SubmapAutoMap adversarial bounds,
        plus mission_nav LidarBystanderTracker FOV-edge walker & blocked_timeout_s preservation."""
        pts_l = np.array(
            [[-3.0, -3.0 + i * 0.05] for i in range(120)]
            + [[-3.0 + i * 0.05, -3.0] for i in range(120)],
            dtype=np.float64,
        )
        m = sl.GridMap.build(pts_l, res=0.1, min_hits=1)
        pyr_u8 = sl.BnBPyramidU8(m, sigma=float("nan"), max_depth=30)
        self.assertEqual(pyr_u8.sigma, 0.22)
        self.assertEqual(pyr_u8.max_depth, 6)
        pts_g = np.full((80, 2), 20.0, dtype=np.float64)
        pts_g[0] = [-3.0, -3.0]
        self.assertFalse(sl.bnb_u8_search(pyr_u8, pts_g, (0, 0, 0), 1.0, 30.0, min_score_frac=0.35)["matched"])
        self.assertFalse(sl.bnb_u8_search(pyr_u8, pts_l[:60], (0, 0, 0), float("nan"), 30.0)["matched"])
        self.assertFalse(sl.bnb_u8_search(pyr_u8, pts_l[:60], (0, 0, 0), 1.0, 30.0, ang_step_deg=-1.0)["matched"])

        # SubmapAutoMap empty / degenerate / 60-same-pose / save+load empty / huge jump
        sm_e = sl.SubmapAutoMap(res=float("nan"), novelty_dist_m=-1.0)
        self.assertIsNone(sm_e.stitch_global_grid()[0])
        self.assertFalse(sm_e.relocalize_global([pts_l[:60]], [(0, 0, 0)])["matched"])
        with tempfile.TemporaryDirectory() as td:
            pe = os.path.join(td, "empty_submap.npz")
            sm_e.save_graph(pe)
            loaded, _ = sl.SubmapAutoMap.load_graph(pe)
            self.assertEqual(len(loaded.submaps), 0)
        sm_e.step(0, np.zeros((0, 2)), (0, 0, 0))
        sm_e.step(1, np.array([1.0, 2.0]), (0, 0, 0))
        sm_e.step(2, np.full((20, 2), np.nan), (float("nan"), 0, 0))

        sm_same = sl.SubmapAutoMap(res=0.1, submap_max_scans=20, submap_min_scans=5)
        for i in range(60):
            sm_same.step(i, pts_l[:60], (0.0, 0.0, 0.0))
        sm_same.finish()
        self.assertEqual(len(sm_same.submaps), 1)
        self.assertIsNotNone(sm_same.stitch_global_grid()[0])

        # Real moving walker crossing D430 FOV-edge bins 63-65 / 7-9 must still be tracked
        bt = mnav.LidarBystanderTracker()
        det_ticks = 0
        for i in range(30):
            t = 1.0 + i * 0.1
            y_p = -2.2 + 1.2 * (i * 0.1)
            x_p = 2.5
            ang = math.atan2(y_p, x_p) % (2.0 * math.pi)
            r_cm = int(round(math.hypot(x_p, y_p) * 100.0))
            k = int(round(ang / math.radians(5.0))) % 72
            bins = [65535] * 72
            bins[k] = r_cm
            bins[(k + 1) % 72] = r_cm
            obs, _ = bt.update(t, (0.0, 0.0), 0.0, bins)
            if obs:
                det_ticks += 1
        self.assertGreaterEqual(det_ticks, 15)


if __name__ == "__main__":
    unittest.main()
