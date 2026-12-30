#!/usr/bin/env python3
"""Comprehensive offline verification suite for Flight #11 RTH, Autonomy & Ops Hardening.

Covers every item delivered by rth-autonomy:
  1. Python 3.6 AST + no-pymavlink + bench_ctl.py stdlib-only compliance
  2. Handover #2: Flight #11 RTH 2 replay (0.00 deg blind spin vs 73-94 deg) + freeze/resume
  3. SOTA Perception-Aware Yaw (PAMPC/RAPTOR) scaling, lateral crabbing, and lidar_odom mode
  4. Handover #8: Box ~1.0 m from home escape, BFS reachable wait spot, EGO nudge, DWA glide, S-bend
  5. Handover #9: Opt-in gated belly precision-pad terminal guidance (PadGuidanceGate + fallback + /pad/set)
  6. Battery R_int sag-compensated resting voltage telemetry/gating + hard loaded safety floor
  7. Handover #3: Pilot non-blocking spoken callouts (VoiceAnnouncer, RthVoiceMonitor, headless Qt Main)
  8. Handover #4: bench_ctl.py atomic unique bag allocation (clock-reset safe) + zero /ros_entrypoint.sh lag

Run:
  QT_QPA_PLATFORM=offscreen python3 -m pytest real/laptop/test_rth_hardening.py -v
"""
import ast
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("FLIGHT_NO_AUTO_AP", "1")

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LAPTOP_DIR = os.path.join(REPO, "real", "laptop")
for _d in (JETSON_DIR, LAPTOP_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import bench_ctl  # noqa: E402
import flight_console  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node  # noqa: E402
import rth  # noqa: E402


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

def _raycast_72_bins(pos_ne, yaw, boxes, max_m=8.0):
    """Exact 72 x 5 deg BODY_FRD raycaster (cm) against axis-aligned boxes (n0, n1, e0, e1)."""
    bins = np.full(rth.NB, int(round(max_m * 100.0)), dtype=np.uint16)
    pn, pe = float(pos_ne[0]), float(pos_ne[1])
    for i in range(rth.NB):
        ang = yaw + math.radians(i * 5.0)
        cn, ce = math.cos(ang), math.sin(ang)
        best = max_m
        for n0, n1, e0, e1 in boxes:
            tmin, tmax = 0.0, best
            ok = True
            for p, d, b0, b1 in ((pn, cn, n0, n1), (pe, ce, e0, e1)):
                if abs(d) < 1e-9:
                    if p < b0 or p > b1:
                        ok = False
                        break
                else:
                    t1, t2 = (b0 - p) / d, (b1 - p) / d
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        ok = False
                        break
            if ok and 0.05 < tmin < best:
                best = tmin
        bins[i] = int(round(best * 100.0))
    return bins


def _seed_flying_exec(cfg=None, t=10.0, pos_ned=(4.0, 0.0, -1.5), yaw=0.0,
                      voltage_v=15.6, current_a=18.0, vio_q=92, vio_src="vio", n_feat=20):
    """Create a ready-to-fly OffboardExecutive with captured home at (0, 0, 0) and fresh sensors."""
    cfg = cfg or oe.ExecConfig(dry_run=False, require_rc=True, require_obs=True, require_vio=True)
    tr = oe.MockTransport()
    ex = oe.OffboardExecutive(config=cfg, transport=tr)
    # 1. Capture home on the ground at (0, 0, 0)
    ex.update_land_detected(t - 5.0, landed=True, ground_contact=True)
    ex.update_local_position(t - 5.0, x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0,
                             heading=0.0, dist_bottom=0.20, dist_bottom_valid=True)
    ex.update_status(t - 5.0, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL, pre_flight_checks_pass=True)
    # 2. Move airborne to pos_ned
    ex.update_land_detected(t, landed=False, ground_contact=False)
    ex.update_local_position(t, x=pos_ned[0], y=pos_ned[1], z=pos_ned[2],
                             vx=0.0, vy=0.0, vz=0.0, heading=yaw,
                             dist_bottom=-pos_ned[2], dist_bottom_valid=True)
    ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL, pre_flight_checks_pass=True)
    ex.update_rc(t, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, aux=(0.0,) * 6, valid=True)
    ex.update_battery(t, voltage_v=voltage_v, remaining=0.75, cell_count=4, current_a=current_a, connected=True)
    ex.update_vio(t, quality=vio_q, lag_ms=25.0, source=vio_src, vio_q=vio_q, n_feat=n_feat)
    ex.update_attitude(t, roll=0.02, pitch=-0.01)
    ex.update_obstacles(t, np.full(rth.NB, 450, dtype=np.uint16))
    return ex, tr


def _enter_active_rth(ex, tr, t_start=10.0, height_m=1.5):
    """Run start_rth + 2.0 s prestream + Offboard ACK handshake cleanly into STATE_ACTIVE_RTH."""
    ok, msg = ex.start_rth(t_start, height_m=height_m, use_breadcrumbs=False, reason="test_rth")
    assert ok, "start_rth failed: %s" % msg
    t = t_start
    dt = 0.05
    for _ in range(60):
        t += dt
        ex.update_local_position(t, x=ex._lpos["x"], y=ex._lpos["y"], z=ex._lpos["z"],
                                 vx=0.0, vy=0.0, vz=0.0, heading=ex._lpos["heading"],
                                 dist_bottom=-ex._lpos["z"], dist_bottom_valid=True)
        ex.update_rc(t, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, aux=(0.0,) * 6, valid=True)
        ex.update_battery(t, voltage_v=ex._bat["voltage_v"], remaining=0.75, cell_count=4,
                          current_a=ex._bat["current_a"], connected=True)
        ex.update_vio(t, quality=ex._vio["quality"], lag_ms=25.0, source=ex._vio["source"],
                      vio_q=ex._vio.get("vio_q"), n_feat=ex._vio.get("n_feat"))
        ex.update_attitude(t, roll=0.02, pitch=-0.01)
        ex.update_obstacles(t, ex._obs["bins"])
        # Acknowledge DO_SET_MODE -> Offboard once emitted
        if tr.commands and ex._status["nav_state"] != oe.NAV_OFFBOARD:
            ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, pre_flight_checks_pass=True)
        else:
            ex.update_status(t, oe.ARMING_STATE_ARMED, ex._status["nav_state"], pre_flight_checks_pass=True)
        ex.step(t)
        if ex.state == oe.STATE_ACTIVE_RTH:
            return t
    raise AssertionError("Executive did not reach STATE_ACTIVE_RTH (state=%s, reason=%s)" % (
        ex.state, ex.last_reason))


# ===========================================================================
# 1. Static Compatibility & Stdlib Audits
# ===========================================================================

class TestStaticCompatAndStdlib(unittest.TestCase):
    JETSON_OWNED = (
        "real/jetson/nav_primitives.py",
        "real/jetson/rth.py",
        "real/jetson/offboard_exec.py",
        "real/jetson/offboard_node.py",
        "real/jetson/mission_nav.py",
        "real/jetson/bench_ctl.py",
    )

    def test_python36_ast_and_no_pymavlink(self):
        """All edited Jetson scripts must stay strictly Python 3.6 compatible and pymavlink-free."""
        for rel in self.JETSON_OWNED:
            path = os.path.join(REPO, rel)
            with open(path, "r") as fp:
                src = fp.read()
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                self.assertNotEqual(type(node).__name__, "NamedExpr",
                                    "walrus operator (Py3.8+) in %s" % rel)
                self.assertNotEqual(type(node).__name__, "Match",
                                    "match statement (Py3.10+) in %s" % rel)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("pymavlink", alias.name, "pymavlink forbidden in %s" % rel)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn("pymavlink", node.module, "pymavlink forbidden in %s" % rel)
                # Reject PEP-585 runtime generic subscripting like list[int] / dict[str, int]
                if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                    if node.value.id in ("list", "dict", "set", "tuple", "frozenset"):
                        self.fail("PEP-585 generic %s[...] (Py3.9+) in %s:%d" % (
                            node.value.id, rel, getattr(node, "lineno", 0)))

    def test_bench_ctl_stdlib_only(self):
        path = os.path.join(REPO, "real/jetson/bench_ctl.py")
        with open(path, "r") as fp:
            tree = ast.parse(fp.read(), filename=path)
        stdlib = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib, "non-stdlib import %s in bench_ctl.py" % top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib, "non-stdlib import %s in bench_ctl.py" % top)


# ===========================================================================
# 2. Handover #2: Flight #11 RTH 2 Replay & Blind-Spin Freeze / Resume
# ===========================================================================

class TestHandover2Flight11BlindSpinReplay(unittest.TestCase):
    F11_SUP_CSV = os.path.join(
        REPO, "data_bench/flight_sessions/20261219_202902/jetson/pos_supervisor_20261209_103626.csv")
    F11_OB_JSONL = os.path.join(
        REPO, "data_bench/flight_sessions/20261219_202902/jetson/offboard_20261209_103626.jsonl")

    def test_flight11_rth2_replay_zero_blind_spin(self):
        """Replay Flight #11 RTH 2 trace: prove 0.00 deg blind yaw slew during holdover/none
        (vs > 70 deg blind spin in Flight #11)."""
        bins = np.full(rth.NB, 400, dtype=np.uint16)
        if os.path.isfile(self.F11_SUP_CSV) and os.path.isfile(self.F11_OB_JSONL):
            sup = []
            with open(self.F11_SUP_CSV, "r") as fp:
                for row in csv.DictReader(fp):
                    tw = float(row["t"])
                    if 1796812814.0 <= tw <= 1796812832.0:
                        sup.append((tw, row["source"], int(float(row["vio_q"]))))
            ob = []
            with open(self.F11_OB_JSONL, "r") as fp:
                for line in fp:
                    d = json.loads(line)
                    if 1796812814.0 <= d["w"] <= 1796812832.0 and d["state"] in ("ACTIVE_RTH", "HOLDING"):
                        ob.append(d)
            self.assertGreater(len(sup), 50)
            self.assertGreater(len(ob), 100)

            def sup_at(w):
                best = sup[0]
                for s in sup:
                    if s[0] <= w:
                        best = s
                    else:
                        break
                return best

            orig_blind_rad = 0.0
            new_blind_rad = 0.0
            ctrl = rth.Return(heading=0.0, height=1.5)
            sim_yaw = ob[0]["yaw"]
            for i in range(1, len(ob)):
                dt = max(0.01, min(0.2, ob[i]["t"] - ob[i - 1]["t"]))
                _, src, vq = sup_at(ob[i]["w"])
                if ob[i]["state"] == "ACTIVE_RTH" and src in ("holdover", "none", "land"):
                    orig_blind_rad += abs(ob[i]["yawspeed"]) * dt
                pos = ob[i]["pos"]
                cmd = ctrl.step(ob[i]["t"], (-pos[0], -pos[1]), sim_yaw, -pos[2], bins,
                                pos_source=src, vio_quality=vq if vq >= 0 else None)
                yr = float(cmd[3])
                sim_yaw = rth.wrap(sim_yaw + yr * dt)
                if src in ("holdover", "none", "land"):
                    new_blind_rad += abs(yr) * dt
            # Actual Flight #11 spun > 70 deg while blind; hardened controller spins 0.00 deg!
            self.assertGreater(math.degrees(orig_blind_rad), 70.0)
            self.assertEqual(new_blind_rad, 0.0)
            self.assertEqual(ctrl.last_yaw_mode, "frozen_blind")
        else:
            # Embedded Flight #11 RTH 2 equivalent fallback (when data_bench is absent)
            ctrl = rth.Return(heading=0.0, height=1.5)
            sim_yaw = 0.08
            blind_rad = 0.0
            t = 255.0
            for k in range(160):
                t += 0.05
                src = "vio" if k < 25 else ("holdover" if k < 120 else "none")
                vq = 85 if k < 25 else 15
                cmd = ctrl.step(t, (8.19, 4.61), sim_yaw, 1.5, bins, pos_source=src, vio_quality=vq)
                yr = float(cmd[3])
                sim_yaw = rth.wrap(sim_yaw + yr * 0.05)
                if src in ("holdover", "none", "land"):
                    blind_rad += abs(yr) * 0.05
            self.assertEqual(blind_rad, 0.0)

    def test_freeze_on_pos_loss_and_smooth_resume_on_recovery(self):
        """Dropping to holdover/none must freeze yaw immediately; restoring vio/lidar resumes turn."""
        ctrl = rth.Return(heading=0.0, height=1.5)
        bins = np.full(rth.NB, 450, dtype=np.uint16)
        yaw = 0.0  # facing north; home is south (-5, 0) -> 180 deg turn needed
        t = 0.0
        dt = 0.05

        # 1. Start turning with healthy VIO
        for _ in range(10):
            t += dt
            cmd = ctrl.step(t, (-5.0, 0.0), yaw, 1.5, bins, pos_source="vio", vio_quality=92, n_feat=22)
            yaw = rth.wrap(yaw + float(cmd[3]) * dt)
        self.assertGreater(abs(yaw), math.radians(3.0))
        yaw_before_loss = yaw

        # 2. Drop to holdover then none for 4.0 s: ZERO yaw slew, ZERO XY motion
        for k in range(80):
            t += dt
            src = "holdover" if k < 40 else "none"
            cmd = ctrl.step(t, (-5.0, 0.0), yaw, 1.5, bins, pos_source=src, vio_quality=18, n_feat=2)
            self.assertEqual(float(cmd[3]), 0.0, "non-zero yaw rate while %s" % src)
            self.assertEqual(float(cmd[0]), 0.0)
            self.assertEqual(float(cmd[1]), 0.0)
            self.assertEqual(ctrl.last_yaw_mode, "frozen_blind")
            yaw = rth.wrap(yaw + float(cmd[3]) * dt)
        self.assertEqual(yaw, yaw_before_loss)

        # 3. Restore lidar/vio: turn resumes cleanly and reaches return phase
        resumed = False
        for _ in range(300):
            t += dt
            cmd = ctrl.step(t, (-5.0, 0.0), yaw, 1.5, bins, pos_source="lidar", vio_quality=80, n_feat=16)
            if abs(float(cmd[3])) > 0.05:
                resumed = True
            yaw = rth.wrap(yaw + float(cmd[3]) * dt)
            if ctrl.phase == "return":
                break
        self.assertTrue(resumed)
        self.assertEqual(ctrl.phase, "return")

    def test_executive_plumbs_vio_quality_n_feat_and_source_into_rth(self):
        """OffboardExecutive must pass pos_source/vio_q/vio_n_feat into Return and freeze yaw on holdover."""
        ex, tr = _seed_flying_exec(pos_ned=(5.0, 0.0, -1.5), yaw=0.0, vio_q=92, vio_src="vio", n_feat=20)
        t = _enter_active_rth(ex, tr, t_start=10.0, height_m=1.5)
        # Drop supervisor to holdover while RTH is still turning in 'face'
        t += 0.05
        ex.update_local_position(t, x=5.0, y=0.0, z=-1.5, vx=0.0, vy=0.0, vz=0.0,
                                 heading=0.0, dist_bottom=1.5, dist_bottom_valid=True)
        ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, pre_flight_checks_pass=True)
        ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, aux=(0.0,) * 6, valid=True)
        ex.update_vio(t, quality=15, lag_ms=40.0, source="holdover", vio_q=15, n_feat=3)
        st = ex.step(t)
        self.assertEqual(tr.setpoints[-1]["yawspeed"], 0.0)
        self.assertEqual(st["rth"]["yaw_mode"], "frozen_blind")
        self.assertEqual(st["rth"]["yaw_scale"], 0.0)
        self.assertEqual(st["safety"]["vio_q_raw"], 15)
        self.assertEqual(st["safety"]["vio_n_feat"], 3)


# ===========================================================================
# 3. SOTA Perception-Aware Yaw Scheduling, Lateral Crabbing & lidar_odom
# ===========================================================================

class TestPerceptionAwareYawAndLidarOdom(unittest.TestCase):
    def test_yaw_rate_scales_monotonically_with_vio_quality_and_features(self):
        """PAMPC/RAPTOR scheduling: yaw_scale drops smoothly as vio_q < 75 or n_feat < 14."""
        bins = np.full(rth.NB, 450, dtype=np.uint16)

        def probe(src, vq, nf):
            c = rth.Return(heading=0.0, height=1.5)
            cmd = c.step(1.0, (-5.0, 0.0), 0.0, 1.5, bins, pos_source=src, vio_quality=vq, n_feat=nf)
            return c.last_yaw_scale, abs(float(cmd[3])), c.last_yaw_mode

        s_full, yr_full, m_full = probe("vio", 90, 20)
        s_mid_q, yr_mid_q, m_mid_q = probe("vio", 62, 20)
        s_low_q, yr_low_q, m_low_q = probe("vio", 45, 20)
        s_low_f, yr_low_f, m_low_f = probe("vio", 90, 8)
        s_min_f, yr_min_f, _ = probe("vio", 90, 4)

        self.assertAlmostEqual(s_full, 1.0, places=3)
        self.assertEqual(m_full, "normal")
        self.assertLess(s_mid_q, s_full)
        self.assertGreater(s_mid_q, s_low_q)
        self.assertEqual(m_mid_q, "scaled")
        self.assertAlmostEqual(s_low_q, 0.35, places=3)
        self.assertAlmostEqual(yr_mid_q / yr_full, s_mid_q, places=2)
        self.assertAlmostEqual(yr_low_q / yr_full, s_low_q, places=2)
        self.assertLess(s_low_f, s_full)
        self.assertEqual(m_low_f, "scaled")
        self.assertAlmostEqual(s_min_f, 0.35, places=3)
        self.assertAlmostEqual(yr_min_f / yr_full, 0.35, places=2)

    def test_marginal_vio_crabs_laterally_inside_clear_fov_cone(self):
        """When VIO is marginal (q<75 or n_feat<14) and heading error <= 38 deg on a clear path,
        RTH translates home without yawing (zero rotational blur on weak KLT tracks)."""
        bins = np.full(rth.NB, 500, dtype=np.uint16)
        # Home is due north (5, 0); drone yaw is +25 deg (<= 38 deg crab cone)
        ctrl = rth.Return(heading=0.0, height=1.5)
        t = 1.0
        for _ in range(10):  # 0.50 s ramp (accel limit 1.2 m/s^2)
            t += 0.05
            cmd = ctrl.step(t, (5.0, 0.0), math.radians(25.0), 1.5, bins,
                            pos_source="vio", vio_quality=60, n_feat=10)
            self.assertEqual(float(cmd[3]), 0.0)
        vn, ve, vd, yr = [float(x) for x in cmd]
        self.assertEqual(yr, 0.0)
        self.assertEqual(ctrl.last_yaw_mode, "crabbing")
        self.assertGreater(vn, 0.25)  # actively making progress north toward home
        self.assertLessEqual(math.hypot(vn, ve), ctrl.cfg["crab_speed_ms"] + 1e-3)

        # Outside 38 deg cone (60 deg error) -> must NOT crab; must rotate gently at scaled rate
        ctrl_far = rth.Return(heading=0.0, height=1.5)
        cmd_far = ctrl_far.step(1.0, (5.0, 0.0), math.radians(60.0), 1.5, bins,
                                pos_source="vio", vio_quality=60, n_feat=10)
        self.assertNotEqual(ctrl_far.last_yaw_mode, "crabbing")
        self.assertGreater(abs(float(cmd_far[3])), 0.05)

        # Direct path blocked at 1.0 m ahead -> must NOT crab straight into obstacle
        bins_blk = np.full(rth.NB, 500, dtype=np.uint16)
        bins_blk[0:3] = 100
        bins_blk[-2:] = 100
        ctrl_blk = rth.Return(heading=0.0, height=1.5)
        ctrl_blk.step(1.0, (5.0, 0.0), math.radians(20.0), 1.5, bins_blk,
                      pos_source="vio", vio_quality=60, n_feat=10)
        self.assertNotEqual(ctrl_blk.last_yaw_mode, "crabbing")

    def test_lidar_odom_degraded_usable_throttles_yaw_and_speed(self):
        """@slam-lead 'lidar_odom' source: accepted by supervisor check, never freezes RTH,
        throttles yaw_scale <= 0.55, crabs inside 38 deg, and caps cruise <= 0.38 m/s."""
        bins = np.full(rth.NB, 500, dtype=np.uint16)
        # Large heading error -> turns gently (yaw_scale <= 0.55), does NOT freeze
        ctrl = rth.Return(heading=0.0, height=1.5)
        cmd = ctrl.step(1.0, (-5.0, 0.0), 0.0, 1.5, bins, pos_source="lidar_odom", vio_quality=65, n_feat=18)
        self.assertEqual(ctrl.last_yaw_mode, "scaled")
        self.assertLessEqual(ctrl.last_yaw_scale, 0.55 + 1e-6)
        self.assertGreater(abs(float(cmd[3])), 0.05)

        # Moderate heading error -> crabs smoothly at <= 0.38 m/s
        ctrl2 = rth.Return(heading=0.0, height=1.5)
        cmd2 = ctrl2.step(1.0, (5.0, 0.0), math.radians(20.0), 1.5, bins, pos_source="lidar_odom", vio_quality=65)
        self.assertEqual(ctrl2.last_yaw_mode, "crabbing")
        self.assertEqual(float(cmd2[3]), 0.0)
        self.assertLessEqual(math.hypot(float(cmd2[0]), float(cmd2[1])), 0.38 + 1e-3)

        # Executive treats fresh lidar_odom (q=60) as usable supervisor source
        ex, _ = _seed_flying_exec(vio_q=60, vio_src="lidar_odom")
        self.assertTrue(ex._supervisor_ok(10.0))

    def test_mission_does_not_start_on_lidar_odometry_alone(self):
        # SITL 2026-12-23: VIO lost on the ground, mission started all the same, stopped 58 m from home
        class Stay(object):
            def step(self, *a, **k):
                return (0.0, 0.0, 0.0, 0.0)
        ex, _ = _seed_flying_exec(vio_q=60, vio_src="lidar_odom")
        ok, msg = ex.start_mission(10.0, Stay())
        self.assertFalse(ok)
        self.assertIn("lidar odometry alone", msg)
        self.assertNotEqual(ex.state, oe.STATE_ENTERING)
        for src in ("vio", "lidar", "lidar_r2"):
            ex, _ = _seed_flying_exec(vio_src=src)
            ok, msg = ex.start_mission(10.0, Stay())
            self.assertTrue(ok, "%s: %s" % (src, msg))
        # going home on it stays allowed
        ex, _ = _seed_flying_exec(vio_q=60, vio_src="lidar_odom")
        ok, msg = ex.start_rth(10.0, height_m=1.5, use_breadcrumbs=False, reason="test")
        self.assertTrue(ok, msg)


# ===========================================================================
# 4. Handover #8: Box-Near-Home Escape, Reachable BFS, EGO Nudge & DWA Glide
# ===========================================================================

class TestHandover8BoxNearHomeAndLocalPlanning(unittest.TestCase):
    HALL_WALLS = [
        (-4.0, -3.8, -5.0, 5.0),
        ( 8.0,  8.2, -5.0, 5.0),
        (-4.0,  8.0, -4.2, -4.0),
        (-4.0,  8.0,  4.0,  4.2),
    ]

    def _run_closed_loop(self, boxes, start_ne=(4.5, 0.2), yaw0=0.0, h0=1.5, max_s=65.0):
        ctrl = rth.Return(heading=0.0, height=h0)
        pos = np.array(start_ne, dtype=float)
        yaw = float(yaw0)
        h = float(h0)
        min_center = 99.0
        t = 0.0
        dt = 0.05
        hb_releases = 0
        was_hb = False
        for _ in range(int(max_s / dt)):
            bins = _raycast_72_bins(pos, yaw, boxes)
            min_center = min(min_center, float(np.min(bins)) * 0.01)
            cmd = ctrl.step(t, (-pos[0], -pos[1]), yaw, h, bins,
                            pos_source="vio", vio_quality=92, n_feat=20)
            if was_hb and not ctrl._home_blk_active:
                hb_releases += 1
            was_hb = bool(ctrl._home_blk_active)
            vn, ve, vd, yr = [float(x) for x in cmd]
            pos[0] += vn * dt
            pos[1] += ve * dt
            h = max(0.0, h - vd * dt)
            yaw = rth.wrap(yaw + yr * dt)
            t += dt
            if ctrl.phase in ("land", "hold", "cancel"):
                break
        return {
            "t": t,
            "phase": ctrl.phase,
            "hd": math.hypot(pos[0], pos[1]),
            "min_center": min_center,
            "swept_gap": min_center - 0.40,
            "hb_releases": hb_releases,
            "reason": ctrl.reason,
        }

    def test_handover8_box_1m_from_home_escapes_cleanly_without_chatter(self):
        """Handover #8: box at 1.00 m and 1.02 m from home must NOT hold 2.85 m out after 52 s."""
        for box_d in (1.00, 1.02):
            boxes = self.HALL_WALLS + [(box_d, box_d + 0.60, -0.45, 0.45)]
            res = self._run_closed_loop(boxes, start_ne=(4.5, 0.2), h0=1.5, max_s=65.0)
            self.assertEqual(res["phase"], "hold", "box=%.2f m result: %s" % (box_d, res))
            self.assertLessEqual(res["hd"], 0.65, "held too far out (%.2f m) for box=%.2f m" % (res["hd"], box_d))
            self.assertLess(res["t"], 45.0, "took too long (%.1f s) for box=%.2f m" % (res["t"], box_d))
            self.assertGreaterEqual(res["swept_gap"], 0.70, "clearance violated: %.2f m" % res["swept_gap"])
            self.assertEqual(res["hb_releases"], 0, "home_blocked chattered on box=%.2f m" % box_d)

    def test_box_just_beyond_min_standoff_lands_safely(self):
        """Box at 1.10 m from home (outside min_standoff 1.04 m) lands safely with >= 0.70 m swept gap."""
        boxes = self.HALL_WALLS + [(1.10, 1.70, -0.45, 0.45)]
        res = self._run_closed_loop(boxes, start_ne=(4.5, 0.2), h0=1.5, max_s=65.0)
        self.assertEqual(res["phase"], "land", "expected land, got: %s" % res)
        self.assertLessEqual(res["hd"], 0.30)
        self.assertGreaterEqual(res["swept_gap"], 0.70)

    def test_nearest_reachable_free_point_ignores_unreachable_far_side(self):
        """BFS reachability must choose a spot reachable from cur, never across an impassable wall."""
        m = rth._ObstacleMap(res=0.2)
        # Populate wall across n = 1.0 m spanning full width e in [-5.5, +5.5] + obstacle at home (0, 0)
        for e in np.linspace(-5.5, 5.5, 111):
            c = (int(round(1.0 / m.res)), int(round(float(e) / m.res)))
            m.cells[c] = (1.0, False, False, 3)
        m.cells[(0, 0)] = (1.0, False, False, 3)
        # Drone is on the north side (n = +3.0, e = 0.0); home is at (0, 0).
        # Euclidean nearest free spot to home is on the SOUTH side (n = -1.3), unreachable across the wall!
        pt = m.nearest_reachable_free_point(
            goal=np.array([0.0, 0.0]),
            cur=np.array([3.0, 0.0]),
            need=1.20,
            nav_r=1.04,
            r_max=2.6,
        )
        self.assertIsNotNone(pt)
        # Chosen point MUST be on the north side of the wall (n > 1.0 + 1.15)
        self.assertGreater(float(pt[0]), 2.10, "BFS leaked across wall to n=%.2f!" % float(pt[0]))

    def test_ego_nudge_and_dwa_corner_glide(self):
        """EGO-Planner repulsive nudge pushes grazing waypoints outward; DWA finds safe corner glide."""
        # 1. EGO nudge increases clearance of a waypoint grazing a point obstacle at (2.0, 0.8)
        m = rth._ObstacleMap(res=0.2)
        m.cells[(int(round(2.0 / m.res)), int(round(0.8 / m.res)))] = (1.0, False, False, 3)
        start = np.array([0.0, 0.0])
        goal = np.array([4.0, 0.0])
        dist, ox, oy = m._build_field(start, goal, soft_r=1.55)
        wps = [np.array([2.0, -0.35]), np.array([4.0, 0.0])]
        nudged = m._ego_nudge_waypoints(start, wps, dist, ox, oy, hard_r=1.04, soft_r=1.55)
        self.assertEqual(len(nudged), 2)
        # Final goal waypoint preserved exactly
        np.testing.assert_allclose(nudged[-1], wps[-1])
        # Intermediate waypoint pushed further south (-e) away from obstacle at e=+0.8
        self.assertLess(float(nudged[0][1]), float(wps[0][1]) - 0.03)

        # 2. DWA tangential glide: corner obstacle grazing front-right (+20..+35 deg at 1.45 m), clear left
        ctrl = rth.Return(heading=0.0, height=1.5)
        bins = np.full(rth.NB, 500, dtype=np.uint16)
        bins[4:8] = 145
        ang = np.arange(rth.NB) * (2.0 * math.pi / rth.NB)
        dirs = np.column_stack((np.cos(ang), np.sin(ang)))
        v_dwa = ctrl._dwa_local_glide(
            step_vec=np.array([1.0, 0.0]),
            spd=0.60,
            dirs=dirs,
            bins_arr=bins,
            clear=np.where(bins == rth.UNKNOWN_CM, 0.0, bins.astype(np.float64) * 0.01),
            standoff=1.20,
        )
        self.assertIsNotNone(v_dwa)
        # Should glide left (-e) around the front-right corner instead of braking straight into it
        self.assertLess(float(v_dwa[1]), -0.15)
        self.assertLessEqual(float(np.linalg.norm(v_dwa)), 0.61)

    def test_s_bend_corridor_zero_collision_and_arrival(self):
        """S-bend two-baffle course: 0 collisions, swept clearance >= 0.70 m, lands at home."""
        boxes = [
            (-3.0, -2.8, -5.0, 5.0),
            ( 8.5,  8.7, -5.0, 5.0),
            (-3.0,  8.7, -4.5, -4.3),
            (-3.0,  8.7,  4.3,  4.5),
            # Baffle 1 protruding from west wall at n=4.8 (2.8 m clear gap to baffle 2)
            ( 4.6,  5.0, -4.3,  0.8),
            # Baffle 2 protruding from east wall at n=1.6
            ( 1.4,  1.8, -0.8,  4.3),
        ]
        res = self._run_closed_loop(boxes, start_ne=(6.8, -1.8), yaw0=0.0, h0=1.5, max_s=95.0)
        self.assertEqual(res["phase"], "land", "S-bend failed to land: %s" % res)
        self.assertLessEqual(res["hd"], 0.30)
        self.assertGreaterEqual(res["swept_gap"], 0.70)


# ===========================================================================
# 5. Handover #9: Opt-In Gated Precision-Pad Terminal Guidance
# ===========================================================================

class TestHandover9PrecisionPadGuidance(unittest.TestCase):
    def test_default_off_skips_pad_wait_and_lands_tier3(self):
        """Default pad_guidance_enabled=False: zero risk when flying without a pad."""
        cfg = oe.ExecConfig(dry_run=False)
        self.assertFalse(cfg.pad_guidance_enabled)
        ex, tr = _seed_flying_exec(cfg=cfg, pos_ned=(0.05, 0.02, -1.5), yaw=math.radians(120.0))
        t = _enter_active_rth(ex, tr, t_start=10.0, height_m=1.5)
        # Step over home without any pad fix: should land promptly (no 4 s pad wait, no 120 deg align)
        t0 = t
        landed_cmd = False
        for _ in range(160):
            t += 0.05
            sp = tr.setpoints[-1] if tr.setpoints else {"vel_ned": (0.0, 0.0, 0.0)}
            vd = sp["vel_ned"][2] if sp.get("vel_ned") else 0.0
            new_z = min(-0.20, ex._lpos["z"] + vd * 0.05)
            ex.update_local_position(t, x=0.05, y=0.02, z=new_z, vx=0.0, vy=0.0, vz=vd,
                                     heading=math.radians(120.0), dist_bottom=-new_z, dist_bottom_valid=True)
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, pre_flight_checks_pass=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, aux=(0.0,) * 6, valid=True)
            ex.update_battery(t, voltage_v=15.6, remaining=0.75, cell_count=4, current_a=18.0, connected=True)
            ex.update_vio(t, quality=92, lag_ms=25.0, source="vio", vio_q=92, n_feat=20)
            ex.update_obstacles(t, ex._obs["bins"])
            st = ex.step(t)
            self.assertEqual(st["rth"]["pad_gate_reason"], "disabled")
            if ex.state == oe.STATE_LANDING:
                landed_cmd = True
                break
        self.assertTrue(landed_cmd)
        self.assertLess(t - t0, 5.5)

    def test_pad_guidance_gate_rejections_and_acceptance(self):
        """Every PadGuidanceGate condition rejects invalid fixes and accepts clean A3 locks."""
        cfg = oe.ExecConfig(pad_guidance_enabled=True)
        gate = oe.PadGuidanceGate(cfg)
        good = {"locked": True, "n": 0.10, "e": -0.05, "frames": 4, "contrast": 48, "ids": [0, 7]}

        # Accepted clean lock
        f_ok, why = gate.evaluate(good, fix_t=10.0, t_now=10.1, roll_rad=0.05, pitch_rad=-0.04,
                                  h_m=1.2, home_vec_ne=(0.0, 0.0))
        self.assertIsNotNone(f_ok)
        self.assertEqual(why, "ok")

        # Rejections
        cases = [
            ("no_fix", None, 10.0, 10.1, 0.0, 0.0, 1.2, (0.0, 0.0)),
            ("not_locked", dict(good, locked=False), 10.0, 10.1, 0.0, 0.0, 1.2, (0.0, 0.0)),
            ("stale", good, 9.0, 10.1, 0.0, 0.0, 1.2, (0.0, 0.0)),
            ("height_out_of_range", good, 10.0, 10.1, 0.0, 0.0, 2.8, (0.0, 0.0)),
            ("tilt_exceeded", good, 10.0, 10.1, math.radians(15.0), 0.0, 1.2, (0.0, 0.0)),
            ("low_contrast", dict(good, contrast=12), 10.0, 10.1, 0.0, 0.0, 1.2, (0.0, 0.0)),
            ("insufficient_frames", dict(good, frames=2), 10.0, 10.1, 0.0, 0.0, 1.2, (0.0, 0.0)),
            ("home_disagreement", dict(good, n=2.5, e=0.0), 10.0, 10.1, 0.0, 0.0, 1.2, (0.0, 0.0)),
        ]
        for expected_prefix, fx, ft, tn, rl, pt, h, hv in cases:
            out, reason = gate.evaluate(fx, ft, tn, rl, pt, h, home_vec_ne=hv)
            self.assertIsNone(out, "expected rejection for %s" % expected_prefix)
            self.assertTrue(reason.startswith(expected_prefix), "got %s for %s" % (reason, expected_prefix))

    def test_pad_guidance_gate_fails_closed_on_stale_or_missing_attitude(self):
        """Stale or missing attitude telemetry must fail closed ('attitude_stale'), never silently
        pass 0.0 deg level tilt to PadGuidanceGate."""
        cfg = oe.ExecConfig(dry_run=False, pad_guidance_enabled=True, max_vio_age_s=1.5)
        ex, _ = _seed_flying_exec(cfg=cfg, t=20.0, pos_ned=(0.05, 0.02, -1.2))
        # Overwrite attitude with a 15 s stale 25 deg roll sample
        ex.update_attitude(5.0, roll=math.radians(25.0), pitch=0.0)
        ex.update_pad_fix(20.0, {"locked": True, "n": -0.05, "e": -0.02, "frames": 5, "contrast": 55})
        obs = ex._build_obs(20.0, 0.05)
        self.assertIsNone(obs["fix"])
        self.assertEqual(ex._pad_gate_reason, "attitude_stale")

        # Direct PadGuidanceGate check with att_fresh=False also fails closed
        out, why = ex._pad_gate.evaluate(
            {"locked": True, "n": 0.0, "e": 0.0, "frames": 5, "contrast": 55},
            fix_t=20.0, t_now=20.0, roll_rad=0.0, pitch_rad=0.0, h_m=1.2, att_fresh=False,
        )
        self.assertIsNone(out)
        self.assertEqual(why, "attitude_stale")

    def test_opt_in_valid_a3_lock_uses_tier1_and_no_pad_falls_back_cleanly(self):
        """With pad_guidance_enabled=True: valid A3 lock -> Tier 1 descent to 0.30 m -> Auto.Land;
        no pad seen -> automatic Tier 2/3 fallback after acquire timeout (zero blind align turn!)."""
        # Part A: Valid A3 lock -> Tier 1
        cfg = oe.ExecConfig(dry_run=False, pad_guidance_enabled=True, pad_acquire_timeout_s=2.0)
        ex, tr = _seed_flying_exec(cfg=cfg, pos_ned=(0.08, -0.06, -1.4), yaw=math.radians(110.0))
        t = _enter_active_rth(ex, tr, t_start=10.0, height_m=1.4)
        pos_n, pos_e, pos_z = 0.08, -0.06, -1.4
        yaw = math.radians(110.0)
        tier1_seen = False
        max_abs_yaw_cmd = 0.0
        for _ in range(260):
            t += 0.05
            ex.update_pad_fix(t, {"locked": True, "n": -pos_n, "e": -pos_e, "frames": 5, "contrast": 55, "ids": [0, 7]})
            ex.update_local_position(t, x=pos_n, y=pos_e, z=pos_z, vx=0.0, vy=0.0, vz=0.0,
                                     heading=yaw, dist_bottom=-pos_z, dist_bottom_valid=True)
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, pre_flight_checks_pass=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, aux=(0.0,) * 6, valid=True)
            ex.update_battery(t, voltage_v=15.6, remaining=0.75, cell_count=4, current_a=18.0, connected=True)
            ex.update_vio(t, quality=92, lag_ms=25.0, source="vio", vio_q=92, n_feat=20)
            ex.update_attitude(t, roll=0.02, pitch=-0.02)
            ex.update_obstacles(t, ex._obs["bins"])
            st = ex.step(t)
            if st["rth"]["landing_tier"] == "pad":
                tier1_seen = True
            sp = tr.setpoints[-1]
            max_abs_yaw_cmd = max(max_abs_yaw_cmd, abs(float(sp.get("yawspeed") or 0.0)))
            if ex.state == oe.STATE_LANDING:
                break
            vel = sp.get("vel_ned") or (0.0, 0.0, 0.0)
            pos_n += float(vel[0]) * 0.05
            pos_e += float(vel[1]) * 0.05
            pos_z = min(-0.15, pos_z + float(vel[2]) * 0.05)
        self.assertTrue(tier1_seen, "expected Tier 1 precision pad guidance")
        self.assertEqual(ex.state, oe.STATE_LANDING)
        self.assertLessEqual(-pos_z, 0.40)  # descended down to ~0.30 m under pad lock
        self.assertEqual(max_abs_yaw_cmd, 0.0)  # skipped blind 110 deg align turn!

        # Part B: Opt-in enabled, NO pad seen -> automatic fallback to hover-land (zero blind align!)
        cfg2 = oe.ExecConfig(dry_run=False, pad_guidance_enabled=True, pad_acquire_timeout_s=1.5)
        ex2, tr2 = _seed_flying_exec(cfg=cfg2, pos_ned=(0.04, 0.03, -1.4), yaw=math.radians(110.0))
        t2 = _enter_active_rth(ex2, tr2, t_start=10.0, height_m=1.4)
        pos_z2 = -1.4
        max_yaw2 = 0.0
        for _ in range(240):
            t2 += 0.05
            ex2.update_local_position(t2, x=0.04, y=0.03, z=pos_z2, vx=0.0, vy=0.0, vz=0.0,
                                      heading=math.radians(110.0), dist_bottom=-pos_z2, dist_bottom_valid=True)
            ex2.update_status(t2, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, pre_flight_checks_pass=True)
            ex2.update_rc(t2, 0.0, 0.0, 0.0, 0.0, aux=(0.0,) * 6, valid=True)
            ex2.update_battery(t2, voltage_v=15.6, remaining=0.75, cell_count=4, current_a=18.0, connected=True)
            ex2.update_vio(t2, quality=92, lag_ms=25.0, source="vio", vio_q=92, n_feat=20)
            ex2.update_obstacles(t2, ex2._obs["bins"])
            st2 = ex2.step(t2)
            sp2 = tr2.setpoints[-1]
            max_yaw2 = max(max_yaw2, abs(float(sp2.get("yawspeed") or 0.0)))
            if ex2.state == oe.STATE_LANDING:
                break
            vel2 = sp2.get("vel_ned") or (0.0, 0.0, 0.0)
            pos_z2 = min(-0.15, pos_z2 + float(vel2[2]) * 0.05)
        self.assertEqual(ex2.state, oe.STATE_LANDING)
        self.assertEqual(max_yaw2, 0.0)

    def test_pad_http_ipc_and_shm_ingest(self):
        """POST /pad/set works via CommandBridge & bench_ctl.OFFBOARD_PATHS; ingest_pad_json feeds executive."""
        self.assertIn("/pad/set", bench_ctl.OFFBOARD_PATHS)
        ex, _ = _seed_flying_exec()
        bridge = offboard_node.CommandBridge(ex, lambda: 10.0)
        code, res = bridge.handle("POST", "/pad/set", {"enabled": True})
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])
        self.assertTrue(ex.cfg.pad_guidance_enabled)

        # Ingest .pad_fix.json through offboard_node helper
        td = tempfile.mkdtemp(prefix="pad_shm_")
        try:
            pad_p = os.path.join(td, ".pad_fix.json")
            with open(pad_p, "w") as fp:
                json.dump({"t": 100.0, "locked": True, "n": 0.12, "e": -0.04, "frames": 4, "contrast": 50}, fp)
            ok_pad = offboard_node.ingest_pad_json(ex, json.load(open(pad_p)), 12.0)
            self.assertTrue(ok_pad)
            self.assertIsNotNone(ex._pad_fix)
            self.assertAlmostEqual(ex._pad_fix["n"], 0.12, places=3)
        finally:
            shutil.rmtree(td, ignore_errors=True)


# ===========================================================================
# 6. Battery R_int Sag-Compensated Resting Voltage & Hard Safety Floor
# ===========================================================================

class TestBatterySagCompensation(unittest.TestCase):
    def test_flight11_sag_telemetry_and_opt_in_gating(self):
        """Flight #11 48% 4S pack at 20.8 A dipping to 3.485 V/cell loaded (R_int=0.040 Ohm -> OCV 3.693 V/cell):
        - Default (bat_sag_comp_enabled=False): telemetry exposes resting voltage, legacy loaded gate intact.
        - Opt-in (bat_sag_comp_enabled=True): allows RTH & avoids false critical Auto.Land on sag."""
        # 1. Default OFF: telemetry exposed, legacy loaded gate triggers at 3.485 V/cell
        ex_leg, tr_leg = _seed_flying_exec(voltage_v=3.485 * 4.0, current_a=20.8)
        st_leg = ex_leg.status(10.0)["safety"]
        self.assertFalse(st_leg["bat_sag_comp_enabled"])
        self.assertAlmostEqual(st_leg["battery_v_cell"], 3.485, places=3)
        self.assertAlmostEqual(st_leg["battery_sag_v_cell"], 0.208, places=3)
        self.assertAlmostEqual(st_leg["battery_v_cell_rest"], 3.693, places=3)
        ok_leg, msg_leg = ex_leg.start_rth(10.0)
        self.assertFalse(ok_leg)
        self.assertIn("critical", msg_leg)

        # 2. Opt-in ON: Flight #11 sag (3.485 V/cell @ 20.8 A -> 3.693 V/cell rest) is healthy -> RTH succeeds!
        cfg_comp = oe.ExecConfig(dry_run=False, bat_sag_comp_enabled=True, bat_r_int_pack_ohm=0.040)
        ex_c, tr_c = _seed_flying_exec(cfg=cfg_comp, voltage_v=3.485 * 4.0, current_a=20.8)
        t = _enter_active_rth(ex_c, tr_c, t_start=10.0, height_m=1.5)
        # Sustain 3.485 V/cell @ 20.8 A for 5 s (> 3 s debounce) -> must NOT falsely command Auto.Land!
        for _ in range(100):
            t += 0.05
            ex_c.update_local_position(t, x=4.0, y=0.0, z=-1.5, vx=0.0, vy=0.0, vz=0.0,
                                       heading=0.0, dist_bottom=1.5, dist_bottom_valid=True)
            ex_c.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, pre_flight_checks_pass=True)
            ex_c.update_rc(t, 0.0, 0.0, 0.0, 0.0, aux=(0.0,) * 6, valid=True)
            ex_c.update_battery(t, voltage_v=3.485 * 4.0, remaining=0.48, cell_count=4,
                                current_a=20.8, connected=True)
            ex_c.update_vio(t, quality=92, lag_ms=25.0, source="vio", vio_q=92, n_feat=20)
            ex_c.update_obstacles(t, ex_c._obs["bins"])
            ex_c.step(t)
        self.assertEqual(ex_c.state, oe.STATE_ACTIVE_RTH)

    def test_hard_loaded_floor_and_corrupt_current_sensor_guards(self):
        """Even with bat_sag_comp_enabled=True:
        - Loaded voltage <= 3.30 V/cell hard floor ALWAYS lands / blocks RTH.
        - Corrupt current (> 120 A, negative, or NaN) yields 0.0 sag comp and still lands."""
        cfg = oe.ExecConfig(dry_run=False, bat_sag_comp_enabled=True, bat_r_int_pack_ohm=0.040)

        # Case A: True collapse 3.28 V/cell @ 25 A (resting estimate would be 3.53 > 3.50, but hard floor catches it!)
        ex_a, _ = _seed_flying_exec(cfg=cfg, voltage_v=3.28 * 4.0, current_a=25.0)
        ok_a, msg_a = ex_a.start_rth(10.0)
        self.assertFalse(ok_a)
        self.assertIn("hard loaded floor", msg_a)

        # Case B: Corrupt current sensor (500 A) at 3.44 V/cell -> sag must clamp to 0.0 -> critical!
        ex_b, _ = _seed_flying_exec(cfg=cfg, voltage_v=3.44 * 4.0, current_a=500.0)
        self.assertEqual(ex_b._bat["sag_v_cell"], 0.0)
        ok_b, _ = ex_b.start_rth(10.0)
        self.assertFalse(ok_b)

        # Case C: Missing/NaN current at 3.44 V/cell -> sag = 0.0 -> critical!
        ex_c, _ = _seed_flying_exec(cfg=cfg, voltage_v=3.44 * 4.0, current_a=float("nan"))
        self.assertEqual(ex_c._bat["sag_v_cell"], 0.0)
        ok_c, _ = ex_c.start_rth(10.0)
        self.assertFalse(ok_c)


# ===========================================================================
# 7. Handover #3: Pilot Audio Callouts (VoiceAnnouncer, RthVoiceMonitor, Qt)
# ===========================================================================

class TestHandover3PilotAudioCallouts(unittest.TestCase):
    def test_say_tts_fallback_chain_and_mute(self):
        """say() selects spd-say -> espeak-ng -> espeak -> no-op, non-blocking, respects MUTE."""
        # spd-say available
        launched = []
        ok = flight_console.say(
            "RTH started",
            which_fn=lambda name: "/usr/bin/spd-say" if name == "spd-say" else None,
            popen_fn=lambda cmd, **kw: launched.append(cmd),
        )
        self.assertTrue(ok)
        self.assertEqual(launched[0][0], "/usr/bin/spd-say")

        # Fallback to espeak-ng
        launched.clear()
        ok2 = flight_console.say(
            "RTH holding",
            which_fn=lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None,
            popen_fn=lambda cmd, **kw: launched.append(cmd),
        )
        self.assertTrue(ok2)
        self.assertEqual(launched[0][0], "/usr/bin/espeak-ng")

        # Fallback to espeak
        launched.clear()
        ok3 = flight_console.say(
            "RTH landing",
            which_fn=lambda name: "/usr/bin/espeak" if name == "espeak" else None,
            popen_fn=lambda cmd, **kw: launched.append(cmd),
        )
        self.assertTrue(ok3)
        self.assertEqual(launched[0][0], "/usr/bin/espeak")

        # No TTS binary -> clean silent False (never raises)
        launched.clear()
        self.assertFalse(flight_console.say("x", which_fn=lambda _: None, popen_fn=lambda c, **k: launched.append(c)))
        self.assertEqual(launched, [])

        # FLIGHT_CONSOLE_MUTE=1 -> suppressed
        with mock.patch.dict(os.environ, {"FLIGHT_CONSOLE_MUTE": "1"}):
            self.assertFalse(flight_console.say("x", which_fn=lambda _: "/usr/bin/spd-say",
                                                popen_fn=lambda c, **k: launched.append(c)))

    def test_voice_announcer_rate_limit_cooldown_and_priority(self):
        spoken = []
        ann = flight_console.VoiceAnnouncer(speaker_fn=lambda t: (spoken.append(t) or True),
                                            min_gap_s=1.0, min_repeat_s=5.0)
        self.assertTrue(ann.speak("k1", "first", now=10.0))
        # Rate-limited within min_gap_s
        self.assertFalse(ann.speak("k2", "second", now=10.5))
        # Priority bypasses min_gap_s
        self.assertTrue(ann.speak("k3", "urgent", priority=True, now=10.6))
        # Same key within min_repeat_s blocked
        self.assertFalse(ann.speak("k1", "first again", now=13.0))
        # After cooldown passes -> allowed
        self.assertTrue(ann.speak("k1", "first again", now=16.0))
        self.assertEqual(spoken, ["first", "urgent", "first again"])

    def test_rth_voice_monitor_full_lifecycle_and_low_battery_debounce(self):
        """RthVoiceMonitor announces started, refused (+ concise reason + repeated SC flips),
        holding, resumed, cancelled, landing, and debounced critical low battery."""
        mon = flight_console.RthVoiceMonitor()

        def texts(msgs):
            return [m[1].lower() for m in msgs]

        # Initial poll establishes baseline silently
        self.assertEqual(mon.update({"age": 0.1, "state": "IDLE", "cmd_seq": 1}, None, now=10.0), [])

        # Refused with exact concise reason
        out = texts(mon.update({"age": 0.1, "state": "PREFLIGHT_FAIL", "cmd_seq": 2,
                                "last_reason": "vio_ok: q=12 src=none"}, None, now=12.0))
        self.assertTrue(any("refused" in s and "no position" in s for s in out), out)

        # Repeated SC flip while STILL in PREFLIGHT_FAIL (cmd_seq increments!) -> speaks again!
        out = texts(mon.update({"age": 0.1, "state": "PREFLIGHT_FAIL", "cmd_seq": 3,
                                "last_reason": "sticks_centered: rc deflected"}, None, now=14.0))
        self.assertTrue(any("refused" in s and "stick" in s for s in out), out)

        # Started (live)
        out = texts(mon.update({"age": 0.1, "state": "ENTERING", "target_mode": "rth",
                                "dry_run": False, "cmd_seq": 4}, None, now=16.0))
        self.assertTrue(any("started" in s for s in out), out)

        # Active -> Holding (position lost) -> Resumed -> Landing
        mon.update({"age": 0.1, "state": "ACTIVE_RTH", "active_mode": "rth", "cmd_seq": 4}, None, now=18.0)
        out = texts(mon.update({"age": 0.1, "state": "HOLDING", "active_mode": "rth", "cmd_seq": 4,
                                "last_reason": "VIO/supervisor lost during RTH > 5.0 s"}, None, now=22.0))
        self.assertTrue(any("holding" in s and "no position" in s for s in out), out)

        out = texts(mon.update({"age": 0.1, "state": "ACTIVE_RTH", "active_mode": "rth", "cmd_seq": 4},
                               None, now=26.0))
        self.assertTrue(any("resumed" in s for s in out), out)

        out = texts(mon.update({"age": 0.1, "state": "LANDING", "active_mode": "rth", "cmd_seq": 4},
                               None, now=30.0))
        self.assertTrue(any("landing" in s for s in out), out)

        # Cancelled
        out = texts(mon.update({"age": 0.1, "state": "CANCELLED", "active_mode": "none", "cmd_seq": 5,
                                "last_reason": "pilot stick override"}, None, now=34.0))
        self.assertTrue(any("cancelled" in s for s in out), out)

        # Critical low battery debounce: transient 0.5 s dip ignored, sustained >= 1.5 s fires!
        ob_idle = {"age": 0.1, "state": "IDLE", "cmd_seq": 5}

        def vpx(v_cell):
            return {
                "age": 0.1,
                "fc": {
                    "status": {"age": 0.1, "arming_state": 2},
                    "battery": {"age": 0.1, "connected": True, "voltage_v": v_cell * 4.0, "cell_count": 4, "warning": 0},
                },
            }

        self.assertEqual(mon.update(ob_idle, vpx(3.45), now=40.0), [])
        self.assertEqual(mon.update(ob_idle, vpx(3.45), now=40.5), [])
        self.assertEqual(mon.update(ob_idle, vpx(3.70), now=40.8), [])  # recovered before 1.5 s -> reset!
        self.assertEqual(mon.update(ob_idle, vpx(3.45), now=41.0), [])
        out = texts(mon.update(ob_idle, vpx(3.45), now=42.6))  # >= 1.5 s sustained -> fires!
        self.assertTrue(any("critical battery" in s for s in out), out)

    def test_rth_voice_monitor_no_spurious_refusal_on_unrelated_events_and_flight11_replay(self):
        """Unrelated tail events while state stays PREFLIGHT_FAIL (disarm, LIVE toggle, home capture)
        must NEVER re-trigger 'Return to home refused'; real Flight #11 replay yields exact 10/10 callouts."""
        mon = flight_console.RthVoiceMonitor()
        mon.update({"age": 0.1, "state": "IDLE", "cmd_seq": 5, "events": []}, None, now=10.0)
        out1 = mon.update({
            "age": 0.1, "state": "PREFLIGHT_FAIL", "cmd_seq": 6,
            "last_reason": "vio_ok: q=0 src=none",
            "events": ["[10.0] SC up: RTH refused: vio_ok: q=0 src=none"],
        }, None, now=12.0)
        self.assertEqual(len(out1), 1)
        self.assertEqual(out1[0][0], "rth_refused")

        # Subsequent unrelated events while state stays PREFLIGHT_FAIL & cmd_seq stays 6 -> ZERO callouts!
        for t_ev, ev_txt in (
            (15.0, "[15.0] disarmed: back to DRY-RUN (LIVE lasts one flight)"),
            (20.0, "[20.0] LIVE for the next flight: RTH / mission commands WILL be sent"),
            (25.0, "[25.0] home captured (arming)"),
        ):
            out_u = mon.update({
                "age": 0.1, "state": "PREFLIGHT_FAIL", "cmd_seq": 6,
                "last_reason": "vio_ok: q=0 src=none",
                "events": ["[10.0] SC up: RTH refused: vio_ok: q=0 src=none", ev_txt],
            }, None, now=t_ev)
            self.assertEqual(out_u, [], "spurious callout on unrelated event %s: %s" % (ev_txt, out_u))

        # Real Flight #11 full console.jsonl replay (1,023 /flight snapshots) when data_bench is present
        f11_console = os.path.join(REPO, "data_bench/flight_sessions/20261219_202902/console.jsonl")
        if os.path.isfile(f11_console):
            mon11 = flight_console.RthVoiceMonitor()
            keys = []
            with open(f11_console, "r") as fp:
                for line in fp:
                    rec = json.loads(line)
                    if rec.get("kind") != "flight":
                        continue
                    d = rec.get("data") or {}
                    for k, _txt, _pr, _cd in mon11.update(d.get("offboard"), d.get("vio_px4"), now=rec["t"]):
                        keys.append(k)
            self.assertEqual(keys.count("map_lock"), 3)   # once per flight in this session (2026-12-23)
            keys = [k for k in keys if k != "map_lock"]
            self.assertEqual(keys, [
                "rth_started", "rth_landing",
                "rth_refused", "rth_refused", "rth_started", "rth_holding", "rth_cancelled", "rth_refused",
                "rth_started", "rth_landing",
            ])

    def test_rth_voice_monitor_sag_comp_battery_consistency(self):
        """When executive reports bat_sag_comp_enabled=True, voice monitor agrees with resting EMA
        and enforces the 3.30 V/cell absolute hard loaded floor."""
        mon = flight_console.RthVoiceMonitor()
        vpx_armed = {"age": 0.1, "fc": {"status": {"age": 0.1, "arming_state": 2}}}

        # 1. Flight #11 sag: loaded=3.485 V/cell, resting=3.693 V/cell, sag_comp=True -> NO false alarm!
        ob_sag_ok = {
            "age": 0.1, "state": "ACTIVE_RTH", "cmd_seq": 1,
            "safety": {"bat_sag_comp_enabled": True, "battery_v_cell_ema": 3.485, "battery_v_cell_rest_ema": 3.693},
        }
        mon.update(ob_sag_ok, vpx_armed, now=10.0)
        self.assertEqual(mon.update(ob_sag_ok, vpx_armed, now=12.5), [])

        # 2. Hard loaded floor breach: loaded=3.28 <= 3.30 even with rest=3.53 -> FIRES after 1.5 s!
        ob_hard = {
            "age": 0.1, "state": "ACTIVE_RTH", "cmd_seq": 1,
            "safety": {"bat_sag_comp_enabled": True, "battery_v_cell_ema": 3.28, "battery_v_cell_rest_ema": 3.53},
        }
        self.assertEqual(mon.update(ob_hard, vpx_armed, now=20.0), [])
        out_hard = mon.update(ob_hard, vpx_armed, now=21.6)
        self.assertEqual(len(out_hard), 1)
        self.assertEqual(out_hard[0][0], "critical_battery")
        self.assertIn("3.28", out_hard[0][1])

        # 3. True depleted resting voltage: rest=3.45 <= 3.50 (loaded=3.38) -> FIRES after 1.5 s!
        mon2 = flight_console.RthVoiceMonitor()
        ob_rest_low = {
            "age": 0.1, "state": "ACTIVE_RTH", "cmd_seq": 1,
            "safety": {"bat_sag_comp_enabled": True, "battery_v_cell_ema": 3.38, "battery_v_cell_rest_ema": 3.45},
        }
        mon2.update(ob_rest_low, vpx_armed, now=30.0)
        out_rest = mon2.update(ob_rest_low, vpx_armed, now=31.6)
        self.assertEqual(len(out_rest), 1)
        self.assertEqual(out_rest[0][0], "critical_battery")
        self.assertIn("3.45", out_rest[0][1])

    def test_headless_flight_console_emits_rth_voice_callouts(self):
        """Headless Qt flight_console.Main dispatches RTH callouts through flight_console.say."""
        from PyQt5 import QtCore, QtWidgets
        import preflight as pf
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        td = tempfile.mkdtemp(prefix="fc_voice_qt_")
        old_sess = pf.SESS_DIR
        pf.SESS_DIR = td
        spoken = []
        bg_classes = (
            flight_console.FrameSource,
            flight_console.Poller,
            flight_console.IrPoller,
            flight_console.FlightPoller,
        )
        orig_starts = {c: c.start for c in bg_classes}
        try:
            for c in bg_classes:
                c.start = lambda self: None
            with mock.patch.object(flight_console, "say", side_effect=lambda txt: (spoken.append(txt) or True)):
                win = flight_console.Main()
                try:
                    win.timer.stop()
                    for timer in win.findChildren(QtCore.QTimer):
                        timer.stop()
                    base_payload = {
                        "t": time.time(),
                        "vio_px4": {"age": 0.1, "q": 90, "source": "vio",
                                    "fc": {"battery": {"age": 0.1, "connected": True, "voltage_v": 15.4, "cell_count": 4}}},
                        "offboard": {"age": 0.1, "state": "IDLE", "cmd_seq": 1, "active_mode": "none"},
                    }
                    win.on_flight(base_payload)
                    self.assertEqual(spoken, [])
                    # Transition to ACTIVE_RTH -> should speak!
                    rth_payload = dict(base_payload)
                    rth_payload["offboard"] = {"age": 0.1, "state": "ACTIVE_RTH", "cmd_seq": 2,
                                               "active_mode": "rth", "dry_run": False}
                    win.on_flight(rth_payload)
                    self.assertTrue(any("return to home" in s.lower() for s in spoken), spoken)
                finally:
                    try:
                        win.slog.f.close()
                    except Exception:
                        pass
                    win.hide()
                    app.processEvents()
        finally:
            for c, fn in orig_starts.items():
                c.start = fn
            pf.SESS_DIR = old_sess
            shutil.rmtree(td, ignore_errors=True)


# ===========================================================================
# 8. Handover #4: bench_ctl.py Atomic Bag Naming & Zero /ros_entrypoint.sh Lag
# ===========================================================================

class TestHandover4BenchCtlBagReliability(unittest.TestCase):
    def test_read_only_docker_health_and_cli_fallback(self):
        import io
        with mock.patch.object(bench_ctl.socket, "socket") as factory, mock.patch.object(bench_ctl, "sh") as cli:
            sock = factory.return_value.__enter__.return_value
            def reply(code, payload):
                sock.makefile.return_value = io.BytesIO(
                    ("HTTP/1.0 %s test\r\n\r\n%s" % (code, payload)).encode())
            reply(200, '{"State":{"Running":true}}')
            self.assertTrue(bench_ctl.container_running())
            self.assertTrue(sock.sendall.call_args[0][0].startswith(b"GET /containers/drone-ros-vio/json "))
            reply(200, '{"Id":"abc"}')
            self.assertTrue(bench_ctl._docker_status(image=True))
            self.assertTrue(sock.sendall.call_args[0][0].startswith(b"GET /images/drone-ros:vio/json "))
            reply(404, '{}')
            self.assertFalse(bench_ctl.container_running())
            cli.assert_not_called()
            cli.return_value = (0, "true")
            for payload in ('{', '{}', '{"State":{"Running":"false"}}'):
                reply(200, payload)
                self.assertTrue(bench_ctl.container_running())
            self.assertEqual(cli.call_count, 3)

    def test_allocate_rec_name_clock_reset_collision_and_no_overwrite(self):
        """Simulates Jetson reboot resetting clock to 2026-12-09 10:36:59 when that folder exists:
        must allocate _02, _03, ... without creating the bag dir or touching existing sidecars."""
        td = tempfile.mkdtemp(prefix="bench_ctl_rec_")
        try:
            # 2026-12-09 10:36:59 UTC
            ts_dec09 = 1796812619.0
            old_dir = os.path.join(td, "rec_20261209_103659")
            os.makedirs(old_dir)
            old_meta = os.path.join(old_dir, "meta.json")
            old_marks = os.path.join(old_dir, "marks.csv")
            with open(old_meta, "w") as fp:
                fp.write('{"original": true}\n')
            with open(old_marks, "w") as fp:
                fp.write("t_unix,label\n1.0,original\n")

            n1, lp1 = bench_ctl.allocate_rec_name(td, now_utc=ts_dec09)
            n2, lp2 = bench_ctl.allocate_rec_name(td, now_utc=ts_dec09)
            self.assertEqual(n1, "rec_20261209_103659_02")
            self.assertEqual(n2, "rec_20261209_103659_03")
            # Must NOT create the bag directories (ros2 bag record creates them itself)
            self.assertFalse(os.path.exists(os.path.join(td, n1)))
            self.assertFalse(os.path.exists(os.path.join(td, n2)))
            # Lockfiles exist and names match _SAFE_REC_RE
            self.assertTrue(os.path.isfile(lp1))
            self.assertTrue(os.path.isfile(lp2))
            self.assertIsNotNone(bench_ctl._SAFE_REC_RE.match(n1))
            self.assertIsNotNone(bench_ctl._SAFE_REC_RE.match(n2))
            # Original bag sidecars completely untouched
            self.assertEqual(open(old_meta).read(), '{"original": true}\n')
            self.assertEqual(open(old_marks).read(), "t_unix,label\n1.0,original\n")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_allocate_rec_name_concurrent_threads_strictly_unique(self):
        td = tempfile.mkdtemp(prefix="bench_ctl_conc_")
        try:
            ts = 1796812619.0
            results = []
            lock = threading.Lock()
            barrier = threading.Barrier(12)

            def worker():
                barrier.wait()
                n, _ = bench_ctl.allocate_rec_name(td, now_utc=ts)
                with lock:
                    results.append(n)

            threads = [threading.Thread(target=worker) for _ in range(12)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5.0)
            self.assertEqual(len(results), 12)
            self.assertEqual(len(set(results)), 12, "duplicate recording names allocated: %s" % results)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_start_and_stop_eliminate_ros_entrypoint_stall(self):
        """Recorder.start(), Recorder.stop(), and dexec() must NEVER unconditionally invoke
        /ros_entrypoint.sh (~19.75 s stall), must pass ROS2CLI_NO_DAEMON=1, and must clean locks."""
        td = tempfile.mkdtemp(prefix="bench_ctl_fast_")
        old_data = bench_ctl.DATA
        try:
            bench_ctl.DATA = td
            rec = bench_ctl.Recorder()

            # 1. Verify dexec default (ros_env=False) runs plain bash -c with NO /ros_entrypoint.sh
            ran_cmds = []

            class _FakeRes:
                returncode = 0
                stdout = ""

            def fake_run(cmd, **kw):
                ran_cmds.append(list(cmd))
                return _FakeRes()

            with mock.patch.object(bench_ctl.subprocess, "run", side_effect=fake_run):
                rc, _ = bench_ctl.dexec("kill -INT 1234", timeout=10)
                self.assertEqual(rc, 0)
                self.assertNotIn("/ros_entrypoint.sh", ran_cmds[-1])
                self.assertEqual(ran_cmds[-1][:4], ["docker", "exec", bench_ctl.CONTAINER, "bash"])

                # ros_env=True uses cached-env fast path + ROS2CLI_NO_DAEMON=1
                rc2, _ = bench_ctl.dexec("ros2 bag reindex /data/rec_x", timeout=30, ros_env=True)
                self.assertEqual(rc2, 0)
                self.assertIn("ROS2CLI_NO_DAEMON=1", ran_cmds[-1])
                self.assertNotIn("/ros_entrypoint.sh", ran_cmds[-1][:-1])
                self.assertIn('AMENT_PREFIX_PATH', ran_cmds[-1][-1])

            # 2. Verify Recorder.start() and Recorder.stop()
            popen_cmds = []

            class _FakePopen:
                def poll(self):
                    return None

                def wait(self, timeout=None):
                    return 0

                def kill(self):
                    pass

            with mock.patch.object(bench_ctl, "container_running", return_value=True), \
                 mock.patch.object(bench_ctl.shutil, "disk_usage",
                                   return_value=mock.Mock(free=20e9)), \
                 mock.patch.object(bench_ctl.subprocess, "Popen",
                                   side_effect=lambda cmd, **kw: (popen_cmds.append(list(cmd)) or _FakePopen())), \
                 mock.patch.object(bench_ctl.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(rec, "_recorder_alive", return_value=False):
                ok, rec_name = rec.start(300, images=False, auto=True, reason="armed")
                self.assertTrue(ok)
                self.assertEqual(len(popen_cmds), 1)
                start_cmd = popen_cmds[0]
                self.assertIn("ROS2CLI_NO_DAEMON=1", start_cmd)
                # /ros_entrypoint.sh must NOT be an argv element (only conditional fallback inside bash -c)
                self.assertNotIn("/ros_entrypoint.sh", start_cmd)
                self.assertEqual(start_cmd[4:6], [bench_ctl.CONTAINER, "bash"])
                lock_p = rec._lock_path
                self.assertTrue(os.path.isfile(lock_p))

                # write_sidecar before bag dir exists must safely no-op (zero docker exec)
                ran_cmds.clear()
                rec.write_sidecar("unfinished")
                self.assertEqual(ran_cmds, [])

                # Create bag dir (as ros2 bag record does) and verify stop() calls fast kill -INT + releases lock
                os.makedirs(os.path.join(td, rec_name))
                ran_cmds.clear()
                ok_s, info = rec.stop("auto: disarmed")
                self.assertTrue(ok_s)
                self.assertFalse(os.path.exists(lock_p))
                # First subprocess.run in stop() is dexec(kill -INT, ros_env=False) -> NO /ros_entrypoint.sh!
                self.assertGreaterEqual(len(ran_cmds), 1)
                self.assertNotIn("/ros_entrypoint.sh", ran_cmds[0])
                self.assertIn("kill -INT", ran_cmds[0][-1])

            # 3. Verify stop() on _Dead skips kill -INT completely
            rec2 = bench_ctl.Recorder()
            rec2.name = "rec_dead_test"
            rec2.t0 = time.time() - 5.0
            rec2.proc = bench_ctl._Dead()
            ran_cmds.clear()
            with mock.patch.object(bench_ctl.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(rec2, "_recorder_alive", return_value=False):
                ok_d, _ = rec2.stop("recorder exited by itself")
                self.assertTrue(ok_d)
                self.assertFalse(any("kill -INT" in " ".join(c) for c in ran_cmds))
        finally:
            bench_ctl.DATA = old_data
            shutil.rmtree(td, ignore_errors=True)


# ===========================================================================
# 9. Milestone 3: Corridors, Moving Bystander, Smooth Jerk, Async Planners
# ===========================================================================

class TestMilestone3UnifiedNavHardening(unittest.TestCase):
    def test_missing_depth_and_interrupted_clear(self):
        import rl_policy_np as rp
        shield = rp.SafetyShield()
        lidar = np.full(rp.N_LIDAR, 6.0)
        def scan(value):
            d = None if value is None else np.full(rp.N_DEPTH, value)
            return shield.observe(d, lidar, dt=0.05)[0][rp.N_DEPTH // 2]
        scan(1.2)
        for value in (1.2, 5, 5, np.nan, 5, None, -1, 5, 5):
            self.assertAlmostEqual(scan(value), 1.2, places=4)
        self.assertAlmostEqual(scan(5), 5.0)

    def test_cancel_in_flight_and_pending(self):
        worker = rth._PlanWorker()
        ctrl = rth.Return(heading=0.0, height=1.5)
        started, release = threading.Event(), threading.Event()
        def plan(*args):
            started.set()
            release.wait(3)
            return [], "ok"
        with mock.patch.object(rth, "_WORKER", worker), mock.patch.object(
                rth, "plan_with_fallbacks", side_effect=plan):
            owner = ctrl._plan_owner
            p = np.zeros(2)
            worker.submit(owner, 1, ctrl._map, p, p, p, False, {})
            self.assertTrue(started.wait(2))
            for seq in range(2, 102):
                worker.submit(owner, seq, ctrl._map, p, p, p, False, {})
                worker.submit_wait_spot(owner, seq, ctrl._map, p, p, 1, 1, 2)
                ctrl.stop("cancel")
            worker.submit(owner + 1, 1, ctrl._map, p, p, p, False, {})
            release.set()
            deadline = time.monotonic() + 2
            while worker.busy(owner + 1) and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertIsNotNone(worker.take(owner + 1))
            self.assertIsNone(worker.take(owner))
            self.assertIsNone(worker.take_wait_spot(owner))

    def test_narrow_corridors_220_and_234_transit_without_replan_storm(self):
        """2.20 m and 2.34 m corridors transit straight home (hd <= 0.15 m, gap >= 0.70 m)
        with zero 20 Hz replan storm (vs 720 replans deadlock at 5.00 m before)."""
        for width, max_plans in ((2.20, 60), (2.34, 4)):
            hw = width * 0.5
            boxes = [
                (-3.0, -2.8, -4.0, 4.0),
                (8.0, 8.2, -4.0, 4.0),
                (-3.0, 8.2, -hw - 0.2, -hw),
                (-3.0, 8.2, hw, hw + 0.2),
            ]
            ctrl = rth.Return(heading=0.0, height=1.5)
            orig_plan = rth.plan_with_fallbacks
            plans = [0]

            def counted(*a, **kw):
                plans[0] += 1
                return orig_plan(*a, **kw)

            pos = np.array([5.0, 0.0], dtype=float)
            yaw = math.pi
            t = 0.0
            dt = 0.05
            min_center = 99.0
            with mock.patch.object(rth, "plan_with_fallbacks", side_effect=counted):
                for _ in range(int(55.0 / dt)):
                    bins = _raycast_72_bins(pos, yaw, boxes)
                    min_center = min(min_center, float(np.min(bins)) * 0.01)
                    cmd = ctrl.step(t, (-pos[0], -pos[1]), yaw, 1.5, bins,
                                    pos_source="vio", vio_quality=92, n_feat=20)
                    pos += cmd[:2] * dt
                    yaw = rth.wrap(yaw + float(cmd[3]) * dt)
                    t += dt
                    if ctrl.phase in ("land", "hold", "cancel"):
                        break
            self.assertLessEqual(float(np.linalg.norm(pos)), 0.15,
                                 "corridor %.2f m failed to reach home: hd=%.2f m" % (width, float(np.linalg.norm(pos))))
            self.assertGreaterEqual(min_center - 0.40, 0.70 - 1e-3,
                                    "corridor %.2f m gap=%.3f m" % (width, min_center - 0.40))
            self.assertLessEqual(plans[0], max_plans,
                                 "corridor %.2f m replan storm: %d plans" % (width, plans[0]))

    def test_rth_headon_moving_bystander_clears_and_leaves_no_ghost_wall(self):
        """Head-on 1.2 m/s walking human in rth.py: min_sep >= 0.80 m (vs 0.01-0.13 m before),
        0 retained ghost wall cells along walked path, and lands cleanly at home."""
        boxes_open = [
            (-4.0, -3.8, -5.0, 5.0),
            (8.0, 8.2, -5.0, 5.0),
            (-4.0, 8.2, -5.0, -4.8),
            (-4.0, 8.2, 4.8, 5.0),
        ]
        for start_n, sync in ((6.0, False), (5.5, True)):
            ctrl = rth.Return(heading=0.0, height=1.5)
            pos = np.array([start_n, 0.0], dtype=float)
            yaw = math.pi
            t = 0.0
            dt = 0.05
            min_sep = 99.0
            human_active = not sync
            ht0 = 0.0
            ghost_after = 0
            for _ in range(int(45.0 / dt)):
                if not human_active and pos[0] <= 4.8:
                    human_active = True
                    ht0 = t
                if human_active and (t - ht0) < 5.0:
                    hn = (2.0 if not sync else 0.8) + 1.2 * (t - ht0)
                    he = 0.0
                    boxes = boxes_open + [(hn - 0.25, hn + 0.25, he - 0.25, he + 0.25)]
                    min_sep = min(min_sep, math.hypot(float(pos[0]) - hn, float(pos[1]) - he))
                else:
                    boxes = boxes_open
                    if human_active and abs((t - ht0) - 5.5) < 0.03:
                        ghost_after = sum(
                            1 for (ix, iy), info in ctrl._map.cells.items()
                            if info[3] >= 2 and not info[2] and 2.0 <= ix * 0.2 <= 6.0 and abs(iy * 0.2) <= 0.4
                        )
                bins = _raycast_72_bins(pos, yaw, boxes)
                cmd = ctrl.step(t, (-pos[0], -pos[1]), yaw, 1.5, bins,
                                pos_source="vio", vio_quality=92, n_feat=20)
                pos += cmd[:2] * dt
                yaw = rth.wrap(yaw + float(cmd[3]) * dt)
                t += dt
                if ctrl.phase in ("land", "hold", "cancel"):
                    break
            self.assertGreaterEqual(min_sep, 0.80, "bystander min_sep=%.3f m" % min_sep)
            self.assertEqual(ghost_after, 0, "ghost wall cells retained: %d" % ghost_after)
            self.assertEqual(ctrl.phase, "land")

    def test_rth_1m_box_detour_smooth_jerk(self):
        """1 m box detour achieves bounded smooth jerk (<< 191.5 m/s^3 legacy spike) and lands."""
        boxes_det = [
            (-4.0, -3.8, -5.0, 5.0),
            (8.0, 8.2, -5.0, 5.0),
            (-4.0, 8.2, -4.2, -4.0),
            (-4.0, 8.2, 4.0, 4.2),
            (2.3, 3.3, -0.5, 0.5),
        ]
        ctrl = rth.Return(heading=0.0, height=1.5)
        pos = np.array([5.5, 0.0], dtype=float)
        yaw = math.pi
        t = 0.0
        dt = 0.05
        vs = []
        for _ in range(int(65.0 / dt)):
            bins = _raycast_72_bins(pos, yaw, boxes_det)
            cmd = ctrl.step(t, (-pos[0], -pos[1]), yaw, 1.5, bins,
                            pos_source="vio", vio_quality=92, n_feat=20)
            vs.append(cmd[:2].copy())
            pos += cmd[:2] * dt
            yaw = rth.wrap(yaw + float(cmd[3]) * dt)
            t += dt
            if ctrl.phase in ("land", "hold", "cancel"):
                break
        vs_arr = np.asarray(vs)
        accs = np.diff(vs_arr, axis=0) / dt
        jerks = np.linalg.norm(np.diff(accs, axis=0) / dt, axis=1)
        self.assertEqual(ctrl.phase, "land")
        self.assertLessEqual(float(np.max(jerks)), 25.0, "max jerk too high: %.2f" % float(np.max(jerks)))
        self.assertLessEqual(float(np.percentile(jerks, 95)), 6.0, "p95 jerk too high: %.2f" % float(np.percentile(jerks, 95)))

    def test_rth_async_wait_spot_nonblocking_and_stale_drop(self):
        """With async_plan=True, Return.step() never blocks on nearest_reachable_free_point()."""
        ctrl = rth.Return(heading=0.0, height=1.5, params={"async_plan": True})
        # Pre-seed dense wall + obstacle right at home (0, 0)
        for e in np.linspace(-5.5, 5.5, 111):
            c = (int(round(1.0 / ctrl._map.res)), int(round(float(e) / ctrl._map.res)))
            ctrl._map.cells[c] = [10.0, False, False, 3, 1.0, float(e)]
        ctrl._map.cells[(0, 0)] = [10.0, False, False, 3, 0.0, 0.0]
        ctrl._home_blk_since = 0.0
        bins = np.full(rth.NB, 450, dtype=np.uint16)

        lat = []
        for k in range(30):
            t = 2.0 + k * 0.05
            t0 = time.perf_counter()
            ctrl.step(t, (-3.0, 0.0), 0.0, 1.5, bins, pos_source="vio", vio_quality=92, n_feat=20)
            lat.append((time.perf_counter() - t0) * 1e3)
            time.sleep(0.005)
        self.assertLess(float(np.percentile(lat, 95)), 2.0, "async RTH wait-spot p95=%.2f ms" % float(np.percentile(lat, 95)))
        self.assertTrue(ctrl._home_blk_active)
        self.assertIsNotNone(ctrl._home_wait_pt)

        # Verify stale wait-spot result (far goal drift) is cleanly discarded
        worker = rth._plan_worker()
        with worker._cv:
            worker._res_wait[ctrl._plan_owner] = (999, np.array([9.0, 9.0]), np.array([3.0, 0.0]), np.array([9.0, 8.0]), None)
        ctrl._home_wait_pt = None
        ctrl.step(4.0, (-3.0, 0.0), 0.0, 1.5, bins, pos_source="vio", vio_quality=92, n_feat=20)
        if ctrl._home_wait_pt is not None:
            self.assertLess(float(np.linalg.norm(ctrl._home_wait_pt - np.array([9.0, 8.0]))), 99.0)
            self.assertFalse(np.allclose(ctrl._home_wait_pt, np.array([9.0, 8.0])))

    def test_smooth_velocity_filter_emergency_brake_jerk_continuity(self):
        """SmoothVelocityFilter emergency_brake must NOT snap self.a[:2] -> 0 or spike jerk > 20 m/s^3."""
        import nav_primitives as npv
        vf = npv.SmoothVelocityFilter()
        vf.reset((0.0, 0.0, 0.0))
        dt = 0.05
        vs = []
        # Accelerate up to 0.85 m/s
        for _ in range(25):
            v, _ = vf.step([0.85, 0.0, 0.0], 0.0, dt, 0.80, 2.50)
            vs.append(v[:2].copy())
        # Trigger emergency brake while actively accelerating
        for _ in range(30):
            v, _ = vf.step([0.0, 0.0, 0.0], 0.0, dt, 0.80, 2.50, emergency_brake=True, brake_accel=1.25)
            vs.append(v[:2].copy())
        vs_arr = np.asarray(vs)
        accs = np.diff(vs_arr, axis=0) / dt
        jerks = np.linalg.norm(np.diff(accs, axis=0) / dt, axis=1)
        self.assertLessEqual(float(np.max(jerks)), 18.0, "emergency-brake max jerk=%.2f" % float(np.max(jerks)))
        self.assertLessEqual(float(np.linalg.norm(vs_arr[-1])), 1e-3)

    def test_mission_nav_async_planner_latency_and_stale_drop(self):
        """MissionNav(async_plan=True) keeps step_exec p95 < 2.0 ms and drops stale plans on task change."""
        import mission_nav as mn
        home = {"n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0, "valid": True}
        boxes = [(2.0, 2.4, -2.5, 2.5), (5.0, 5.4, -1.0, 3.5),
                 (-2.0, 10.0, -4.0, -3.8), (-2.0, 10.0, 3.8, 4.0)]
        obs_b = _raycast_72_bins((0.0, 0.0), 0.0, boxes)
        nav = mn.MissionNav(
            {"id": "async_m", "frame": "home_ned", "tasks": [
                {"type": "goto", "n": 8.0, "e": 0.0, "agl": 1.05},
                {"type": "goto", "n": 8.0, "e": 2.0, "agl": 1.05},
            ]},
            planner_cfg={"async_plan": True},
        )
        lat = []
        for k in range(80):
            t0 = time.perf_counter()
            nav.step_exec({
                "t": k * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 1.05, "home": home, "bins": obs_b, "bins_fresh": True, "fresh": True,
            })
            lat.append((time.perf_counter() - t0) * 1e3)
            time.sleep(0.05)            # 20 Hz as in the node; at 5 ms every step shares the CPU with the search
        self.assertLess(float(np.percentile(lat, 95)), 2.0,
                        "async step_exec p95=%.2f ms" % float(np.percentile(lat, 95)))
        # Advance task -> stale plan with old epoch must be discarded
        worker = mn._mission_plan_worker()
        old_epoch = nav._plan_epoch
        nav._advance_task(5.0, [])
        with worker._cv:
            worker._res[nav._plan_owner] = (
                999, old_epoch, np.array([0.0, 0.0]), np.array([8.0, 0.0]), [(1.0, 1.0)], None, None)
        nav._detour_path = []
        nav.step_exec({
            "t": 5.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "home": home, "bins": obs_b, "bins_fresh": True, "fresh": True,
        })
        self.assertNotEqual(nav._detour_path, [(1.0, 1.0)])

    def test_mission_nav_near_phantom_clear_and_goto_velocity_blend(self):
        """< 1.65 m phantom cell clears after repeated clear depth frames; goto->goto blends smoothly."""
        import mission_nav as mn
        cfg = mn.PlannerConfig(near_clear_frames=10)
        grid = mn.LocalOccupancyGrid(cfg, origin_ne=(0.0, 0.0))
        # Stamp a phantom obstacle 1.20 m ahead inside forward depth cone
        ci_p, cj_p = grid.world_to_cell(1.20, 0.0)
        grid.occ[ci_p, cj_p] = np.float32(cfg.occ_thresh + 0.5)
        grid._dirty = True
        clear_bins = np.full(oe.OBS_NB, 450, dtype=np.uint16)
        # First 5 clear frames must NOT erase (protects real close low table during brief pitch)
        for _ in range(5):
            grid.update_from_bins((0.0, 0.0), 0.0, clear_bins)
        self.assertGreaterEqual(float(grid.occ[ci_p, cj_p]), float(cfg.occ_thresh))
        for _ in range(10):
            grid.update_from_bins((0.0, 0.0), 0.0, None)
            for _ in range(2):
                grid.update_from_bins((0.0, 0.0), 0.0, clear_bins)
        self.assertGreaterEqual(float(grid.occ[ci_p, cj_p]), float(cfg.occ_thresh))
        # Sustained clear depth readings past 2.0 m clear the phantom cell!
        for _ in range(20):
            grid.update_from_bins((0.0, 0.0), 0.0, clear_bins)
        self.assertLess(float(grid.occ[ci_p, cj_p]), float(cfg.occ_thresh))

        # Collinear goto -> goto blend keeps non-zero forward velocity on transition tick
        home = {"n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0, "valid": True}
        nav = mn.MissionNav({
            "id": "blend", "frame": "home_ned",
            "tasks": [
                {"type": "goto", "n": 2.0, "e": 0.0, "agl": 1.05, "speed_ms": 0.65, "accept_radius_m": 0.30},
                {"type": "goto", "n": 5.0, "e": 0.0, "agl": 1.05, "speed_ms": 0.65, "accept_radius_m": 0.30},
            ],
        })
        # Warm velocity up to ~0.6 m/s heading straight north
        for k in range(15):
            nav.step_exec({
                "t": k * 0.05, "dt": 0.05, "pos_ned": (1.0 + k * 0.04, 0.0, -1.05),
                "vel_ned": (0.6, 0.0, 0.0), "yaw": 0.0, "h": 1.05, "home": home,
                "bins": clear_bins, "bins_fresh": True, "fresh": True,
            })
        # Trigger arrival at wp0 (1.90, 0.0) -> transition tick must keep moving forward smoothly!
        act = nav.step_exec({
            "t": 1.0, "dt": 0.05, "pos_ned": (1.90, 0.0, -1.05),
            "vel_ned": (0.6, 0.0, 0.0), "yaw": 0.0, "h": 1.05, "home": home,
            "bins": clear_bins, "bins_fresh": True, "fresh": True,
        })
        self.assertEqual(act["phase"], "transition")
        self.assertGreater(float(act["vn"]), 0.35, "goto->goto stalled on transition: %s" % act)


class TestRdDefaultsAndDashboard(unittest.TestCase):
    def test_vio_autostart_defaults_auto_map(self):
        import vio_autostart as va
        self.assertEqual(va.DEFAULT["lidar_map"], "auto")

    def test_bench_ctl_flight_state_includes_ir_texture_and_pad_fix(self):
        import bench_ctl as bc
        st = bc.flight_state()
        self.assertIn("ir_texture", st)
        self.assertIn("pad_fix", st)

    def test_offboard_node_has_bat_sag_comp_flag(self):
        node_py = os.path.join(REPO, "real", "jetson", "offboard_node.py")
        txt = open(node_py).read()
        self.assertIn('"--bat-sag-comp"', txt)
        self.assertIn("bat_sag_comp_enabled=bool(args.bat_sag_comp)", txt)

    def test_flight_console_renders_tech_stack_and_ocv(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5 import QtCore, QtWidgets
        import flight_console as fc
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        bg_classes = (fc.FrameSource, fc.Poller, fc.IrPoller, fc.FlightPoller)
        patches = [mock.patch.object(c, "start", lambda self: None) for c in bg_classes]
        for p in patches:
            p.start()
        try:
            w = fc.Main()
            try:
                for timer in w.findChildren(QtCore.QTimer):
                    timer.stop()
                self.assertIn("tech", w.lbl)
                self.assertIn("pad_toggle", w.b)
                w.fl = {
                    "vio_px4": {
                        "age": 0.1, "source": "lidar", "q": 95, "rate_hz": 10.0,
                        "fusion_s_belly": 0.96, "fusion_theta_belly_deg": -5.2,
                        "tech": {
                            "fusion_ekf": True, "online_cal": True,
                            "depth_vlidar": True, "lidar_window": 5, "home_anchor": True,
                        },
                        "home_anchor": {"ready": True, "ok": True},
                        "fc": {
                            "status": {"age": 0.1, "arming_state": 1, "nav_state": 2},
                            "battery": {"age": 0.1, "connected": True, "voltage_v": 14.2, "cell_count": 4, "current_a": 20.0},
                        },
                    },
                    "offboard": {
                        "age": 0.1, "state": "IDLE", "dry_run": True,
                        "safety": {"battery_v_cell_rest": 3.76, "bat_sag_comp_enabled": True},
                        "rth": {"pad_guidance_enabled": True, "yaw_mode": "crabbing"},
                        "ready": {"ok": True, "failures": []},
                    },
                    "ir_texture": {"age": 0.2, "backend": "cuda_sm53", "texture_score": 42.3},
                    "pad_fix": {"age": 0.2, "locked": True},
                }
                w._update_fc_hud(w.fl["vio_px4"], True)
                self.assertIn("OCV 3.76 V/c", w.lbl["bat"].text())
                self.assertIn("sag-comp", w.lbl["bat"].text())
                tech_html = w.lbl["tech"].text()
                for tok in ("CUDA", "FusionEKF", "BellyCal", "DepthVLidar", "HomeAnchor", "SagComp", "Pad:LOCK"):
                    self.assertIn(tok, tech_html)
                self.assertEqual(w.b["pad_toggle"].text(), "Pad guide: ON")
            finally:
                w.close()
                app.processEvents()
        finally:
            for p in patches:
                p.stop()


if __name__ == "__main__":
    unittest.main()
