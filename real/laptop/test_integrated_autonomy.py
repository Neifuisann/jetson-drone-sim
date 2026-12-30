#!/usr/bin/env python3
"""End-to-end Integrated Autonomy Contract (#8) Verification Suite.

Verifies the real cross-module production contracts across:
  - OffboardExecutive (real/jetson/offboard_exec.py)
  - Real rth.Return.step_exec(obs) + LegacyRthAdapter parity (real/jetson/rth.py)
  - MissionNav (real/jetson/mission_nav.py)
  - GeneralNavController + SafetyShield (real/jetson/rl_policy_np.py) on BOTH:
      * rl/general_nav_policy.npz (90M baseline)
      * rl/runs/2026-12-17_colab_rd/run_v2/rd_nav_policy.npz (200M Colab R&D v2)
  - PositionSupervisor .vio_px4.json schema (real/jetson/pos_supervisor.py)
  - obstacle_px4 72-bin contract & .obstacles.json writer (real/jetson/obstacle_px4.py)
  - offboard_node CommandBridge, /dev/shm JSON ingestion, and loopback HTTP IPC (127.0.0.1)
  - bench_ctl.proxy_offboard & atomic .offboard.json state round-trip (real/jetson/bench_ctl.py)

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest -v real/laptop/test_integrated_autonomy.py
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LOOPCLOSE_DIR = os.path.join(REPO, "real", "loopclose")
for _p in (JETSON_DIR, LOOPCLOSE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_ctl  # noqa: E402
import mission_nav as mn  # noqa: E402
import obstacle_px4 as obx  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node as onode  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import rl_policy_np as rp  # noqa: E402
import rth  # noqa: E402

POLICY_BASELINE = os.path.join(REPO, "rl", "general_nav_policy.npz")
POLICY_RUN_V2 = os.path.join(REPO, "rl", "runs", "2026-12-17_colab_rd", "run_v2", "rd_nav_policy.npz")


def _strict_json_loads(raw_text):
    """Parse RFC-8259 JSON, rejecting NaN / Infinity / -Infinity tokens."""
    def _bad_const(tok):
        raise ValueError("Non-RFC-8259 JSON token: %r" % (tok,))
    return json.loads(raw_text, parse_constant=_bad_const)


class HomeHeadingFrame(unittest.TestCase):
    def test_goto_and_headings_follow_the_nose_at_arming(self):
        """Flight log 2026-12-20..23: 4 of 14 armings had the nose 150-180 deg from EKF north, so home_ned would fly backwards."""
        m = {"frame": "home_heading", "tasks": [{"type": "goto", "n": 6.0, "e": 1.0, "yaw_policy": "fixed", "yaw_deg": 90.0}]}
        for frame, yaw, want, head in (("home_heading", 0.0, (7.0, 3.0), 90.0), ("home_heading", 180.0, (-5.0, 1.0), -90.0),
                                       ("home_heading", 90.0, (0.0, 8.0), 180.0), ("home_ned", 180.0, (7.0, 3.0), 90.0)):
            ok, err, norm = mn.validate_mission(dict(m, frame=frame))
            self.assertTrue(ok, err)
            nav = mn.MissionNav(norm)
            home = {"n": 1.0, "e": 2.0, "yaw": math.radians(yaw)}
            np.testing.assert_allclose(nav._task_goal_ned(nav.tasks[0], home), want, atol=1e-9)
            np.testing.assert_allclose(nav._waypoints_ned_preview(home), [want], atol=1e-3)
            d = mn.wrap_pi(nav._task_yaw(90.0, home) - math.radians(head))
            self.assertAlmostEqual(d, 0.0, places=6)


def _make_shm_tmpdir(prefix="int_auto_"):
    base = "/dev/shm/tmp" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def _raycast_room_scan(pos_ne, yaw_ned, boxes=(), room_half=9.0, n_rays=360, rmax=8.0):
    """Raycast a 360-deg REP-103 LaserScan (CCW angles from nose) in an indoor NED room.

    boxes: iterable of (n_min, n_max, e_min, e_max) axis-aligned obstacle footprints (m).
    Returns (ranges, angle_min, angle_inc) matching sensor_msgs/LaserScan.
    """
    a0 = -math.pi
    da = (2.0 * math.pi) / float(n_rays)
    ang_ccw = a0 + da * np.arange(n_rays, dtype=np.float64)
    # Body FRD CW angle from nose = -ang_ccw; world NED angle = yaw_ned - ang_ccw
    world_ang = float(yaw_ned) - ang_ccw
    dn = np.cos(world_ang)
    de = np.sin(world_ang)
    pn, pe = float(pos_ne[0]), float(pos_ne[1])
    best = np.full(n_rays, rmax + 2.0, dtype=np.float64)

    # Outer square room walls at +/- room_half
    for coord, d_c in ((pn, dn), (pe, de)):
        pos_m = d_c > 1e-9
        neg_m = d_c < -1e-9
        if np.any(pos_m):
            best[pos_m] = np.minimum(best[pos_m], (room_half - coord) / d_c[pos_m])
        if np.any(neg_m):
            best[neg_m] = np.minimum(best[neg_m], (-room_half - coord) / d_c[neg_m])

    # Interior AABB obstacles (slab intersection; empty interval when parallel & outside slab)
    for n0, n1, e0, e1 in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            in_n = (pn >= n0) and (pn <= n1)
            in_e = (pe >= e0) and (pe <= e1)
            tn_a = (n0 - pn) / dn
            tn_b = (n1 - pn) / dn
            tn_lo = np.where(np.abs(dn) > 1e-9, np.minimum(tn_a, tn_b), -1e9 if in_n else 1e9)
            tn_hi = np.where(np.abs(dn) > 1e-9, np.maximum(tn_a, tn_b), 1e9 if in_n else -1e9)
            te_a = (e0 - pe) / de
            te_b = (e1 - pe) / de
            te_lo = np.where(np.abs(de) > 1e-9, np.minimum(te_a, te_b), -1e9 if in_e else 1e9)
            te_hi = np.where(np.abs(de) > 1e-9, np.maximum(te_a, te_b), 1e9 if in_e else -1e9)
        tmin = np.maximum(tn_lo, te_lo)
        tmax = np.minimum(tn_hi, te_hi)
        hit = (tmax >= np.maximum(0.0, tmin)) & (tmin > 0.05)
        best = np.where(hit, np.minimum(best, tmin), best)

    ranges = np.where(best < rmax, best, np.inf)
    return ranges, a0, da


def _min_clearance_to_room(pos_ne, boxes=(), room_half=9.0):
    """Exact minimum 2D distance from pos_ne to room walls and AABB obstacles (m)."""
    pn, pe = float(pos_ne[0]), float(pos_ne[1])
    d = min(room_half - abs(pn), room_half - abs(pe))
    for n0, n1, e0, e1 in boxes:
        cn = max(n0, min(n1, pn))
        ce = max(e0, min(e1, pe))
        d = min(d, math.hypot(pn - cn, pe - ce))
    return float(d)


def _build_vio_json_from_supervisor(sup, now_wall, roll=0.0, pitch=0.0, yaw=0.0,
                                    lag_ms=22.0, esc_dict=None):
    """Build exact pos_supervisor.py:5295-5360 .vio_px4.json schema from a real PositionSupervisor."""
    src = sup.active_source
    lo = dict(sup.last_out) if sup.last_out is not None else None
    vs = dict(sup.vio_state) if sup.vio_state is not None else None
    lf = dict(sup.lidar_fix) if sup.lidar_fix is not None else None
    ep = list(sup.ekf_pos) if sup.ekf_pos is not None else None
    ev = list(sup.ekf_vel) if sup.ekf_vel is not None else None
    t_sim = sup.ekf_lpos_t if sup.ekf_lpos_t is not None else 0.0
    o = {
        "t": float(now_wall),
        "rate_hz": 10.0 if src != "none" else 0.0,
        "lag_ms": lag_ms if src != "none" else None,
        "session": int(sup.vio_sessions),
        "waiting_fc": False,
        "source": str(src),
        "vel_src": "none",
        "ekf_vel_suspect": bool(t_sim < sup.ekf_vel_suspect_until),
        "hover_hold": bool(sup.hover_hold),
        "reanchors": int(sup.reanchors),
    }
    if vs is not None:
        o["vio_q"] = int(vs["q"])
        o["vio_why"] = vs["why"] or ""
    if src != "none" and lo is not None:
        o.update({
            "q": int(lo.get("quality", 100)),
            "why": src,
            "pos_std": round(float(lo["pos_std"]), 3),
            "corr_m": round(float(lo["corr_m"]), 3),
            "innov_m": round(float(lo["innov_m"]), 3),
            "vio_pos": [round(float(v), 3) for v in lo["pos"]],
            "vio_yaw": round(float(lo["pub_yaw"]), 3),
        })
    elif vs is not None:
        o.update({"q": int(vs["q"]), "why": vs["why"] or "none"})
    else:
        o.update({"q": 0, "why": "no vio"})
    if lf is not None:
        o.update({"lidar_rank": int(lf["rank"]), "lidar_inl": round(float(lf["inl"]), 2), "lidar_n": int(lf["n"])})
    if ep is not None:
        o.update({"ekf_age": 0.02, "ekf_pos": [round(float(v), 3) for v in ep],
                  "ekf_vel": [round(float(v), 3) for v in (ev or [0.0, 0.0, 0.0])]})
    o["att_deg"] = [round(math.degrees(roll), 1), round(math.degrees(pitch), 1), round(math.degrees(yaw), 1)]
    o["fc"] = {}
    if esc_dict is not None:
        o["fc"]["esc"] = dict(esc_dict)
        if esc_dict.get("age", 99.0) < 5.0:
            o["esc_max_c"] = esc_dict.get("max_c")
            o["esc_temps_c"] = esc_dict.get("temps_c")
            o["esc_edt_suspect"] = bool(esc_dict.get("edt_suspect"))
        else:
            o["esc_max_c"] = None
            o["esc_temps_c"] = None
            o["esc_edt_suspect"] = False
    return o


def _obs_state_dict_stub():
    import collections
    now_m = time.monotonic()
    return {
        "t0": now_m - 1.0,
        "h_state": collections.deque([now_m]),
        "h_lidar": collections.deque([now_m]),
        "h_depth_in": collections.deque([now_m]),
        "h_depth": collections.deque([now_m]),
        "h_gaps": collections.deque([(now_m, 0.08)]),
        "prev_b64": None,
    }


def _seed_airborne_exec(ex, t=10.0, pos=(0.0, 0.0, -1.05), yaw=0.0, h=1.05,
                        bins=None, v_bat=16.0, vio_src="vio", vio_q=95,
                        nav=oe.NAV_POSCTL, dist_bottom_valid=True):
    """Bring an OffboardExecutive cleanly from disarmed -> armed home capture -> airborne hover."""
    ex.update_status(t - 2.0, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL)
    ex.update_land_detected(t - 2.0, landed=True, ground_contact=True)
    ex.update_local_position(t - 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, yaw,
                             dist_bottom=0.196, dist_bottom_valid=True)
    # Arm on ground -> captures home at (0, 0, 0, yaw)
    ex.update_status(t - 1.0, oe.ARMING_STATE_ARMED, oe.NAV_POSCTL)
    ex.update_local_position(t - 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, yaw,
                             dist_bottom=0.196, dist_bottom_valid=True)
    # Airborne at requested pose
    ex.update_status(t, oe.ARMING_STATE_ARMED, nav)
    ex.update_land_detected(t, landed=False, ground_contact=False)
    ex.update_local_position(
        t, pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, yaw,
        dist_bottom=h if dist_bottom_valid else oe.NAN,
        dist_bottom_valid=dist_bottom_valid,
    )
    ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), sticks_moving=False)
    ex.update_battery(t, voltage_v=v_bat, remaining=0.80, cell_count=4, current_a=12.0, connected=True, warning=0)
    ex.update_vio(t, quality=vio_q, lag_ms=20.0, source=vio_src, ekf_vel_suspect=False)
    b = np.full(oe.OBS_NB, 801, dtype=np.uint16) if bins is None else np.asarray(bins, dtype=np.uint16)
    ex.update_obstacles(t, b)


def _enter_offboard(ex, t_start, pos=(0.0, 0.0, -1.05), yaw=0.0, h=1.05, bins=None,
                    v_bat=16.0, vio_src="vio", vio_q=95, dt=0.05):
    """Run the 2.0 s pre-stream + DO_SET_MODE(1, 6) ACK + NAV_OFFBOARD entry handshake."""
    t = t_start
    b = np.full(oe.OBS_NB, 801, dtype=np.uint16) if bins is None else np.asarray(bins, dtype=np.uint16)
    nav = oe.NAV_POSCTL
    acked = False
    for _ in range(100):
        t = round(t + dt, 4)
        ex.update_status(t, oe.ARMING_STATE_ARMED, nav)
        ex.update_land_detected(t, landed=False, ground_contact=False)
        ex.update_local_position(t, pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, yaw,
                                 dist_bottom=h, dist_bottom_valid=True)
        ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6, sticks_moving=False)
        ex.update_battery(t, voltage_v=v_bat, remaining=0.80, cell_count=4, connected=True, warning=0)
        ex.update_vio(t, quality=vio_q, lag_ms=20.0, source=vio_src, ekf_vel_suspect=False)
        ex.update_obstacles(t, b)
        ex.step(t)
        if not acked and ex.transport.commands:
            last_cmd = ex.transport.commands[-1]
            if last_cmd["command"] == oe.CMD_DO_SET_MODE and last_cmd["params"][:2] == (1.0, 6.0):
                ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                nav = oe.NAV_OFFBOARD
                acked = True
        if ex.state in (oe.STATE_ACTIVE_MISSION, oe.STATE_ACTIVE_RTH):
            return t
    raise AssertionError("Failed to enter active Offboard state (stuck in %s: %s)" % (ex.state, ex.last_reason))


def _assert_no_arm_and_strict_json(testcase, ex, t):
    """Enforce universal safety invariants: zero ARM/DISARM commands and strict RFC-8259 status JSON."""
    for cmd in ex.transport.commands:
        testcase.assertNotEqual(cmd["command"], oe.CMD_COMPONENT_ARM_DISARM,
                                "SAFETY VIOLATION: ARM/DISARM command emitted!")
    st = ex.status(t)
    raw = json.dumps(st, allow_nan=False)
    parsed = _strict_json_loads(raw)
    testcase.assertIsInstance(parsed, dict)
    return st


# ==============================================================================
# 1. Cross-Module Integration Seam Regression Tests (INT-BUG-01..06)
# ==============================================================================

class TestIntegratedSeamRegressions(unittest.TestCase):
    """Failing-first regression tests for real cross-module Contract #8 seam bugs."""

    def test_int_bug01_pos_supervisor_holdover_lidar_r2_land_and_vio_px4_schema(self):
        """INT-BUG-01 [P0]:
        (a) Real PositionSupervisor emits source='holdover', q=55 when BOTH VIO & lidar fail.
            OffboardExecutive._supervisor_ok() previously returned True (55 >= 50) -> never
            capped speed, never timed out, never paused ACTIVE_RTH, and even allowed fresh entry!
        (b) Real PositionSupervisor source='lidar_r2' (corridor lidar-primary) must stay healthy
            even when OpenVINS q=0, while source='land' (frozen ground latch) must NOT be healthy.
        (c) Legacy vio_px4.py .vio_px4.json omits 'source' key (has q=90, waiting_fc=False) ->
            ingest_vio_json() must infer source='vio' so vio_ok passes."""
        # Drive a REAL PositionSupervisor from healthy VIO -> total loss -> holdover (q=55)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=True, allow_vio=True, holdover_s=4.0)
        q_lvl = ps.quat_from_rpy_wxyz(0.0, 0.0, 0.0)
        cov = [0.0025] * 36
        t_s = 10.0
        for _ in range(15):
            t_s = round(t_s + 0.1, 3)
            sup.on_ekf_att(t_s, q_lvl)
            sup.on_ekf_lpos(t_s, 1.0, 0.0, -1.05, 0.0, 0.0, 0.0, hagl=1.05, hagl_valid=True, xy_valid=True)
            sup.on_vio_pose(t_s, (1.0, 0.0, 1.05), (0.0, 0.0, 0.0, 1.0), cov, t_s)
            sup.on_features("msckf", 18, t_s)
            sup.on_features("slam", 12, t_s)
            sup.step(t_s)
        self.assertEqual(sup.active_source, "vio")

        # Now stop VIO completely (no lidar lock either) -> PositionSupervisor enters 'holdover' with quality=55!
        for _ in range(12):
            t_s = round(t_s + 0.1, 3)
            sup.on_ekf_att(t_s, q_lvl)
            sup.on_ekf_lpos(t_s, 1.0, 0.0, -1.05, 0.0, 0.0, 0.0, hagl=1.05, hagl_valid=True, xy_valid=True)
            sup.step(t_s)
        self.assertEqual(sup.active_source, "holdover")
        self.assertEqual(sup.last_out["quality"], 55)

        vj_hold = _build_vio_json_from_supervisor(sup, now_wall=1700000000.0)
        self.assertEqual(vj_hold["source"], "holdover")
        self.assertEqual(vj_hold["q"], 55)

        # (a1) Fresh mission entry MUST reject source='holdover' (q=55)
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, vio_drop_timeout_s=1.0), transport=oe.MockTransport())
        _seed_airborne_exec(ex, t=10.0, pos=(1.0, 0.0, -1.05), h=1.05)
        onode.ingest_vio_json(ex, vj_hold, 10.0)
        ready = ex.check_entry_ready(10.0)
        self.assertFalse(ready["checks"]["vio_ok"],
                         "INT-BUG-01: pos_supervisor holdover (q=55) wrongly passed check_entry_ready vio_ok!")

        # (a2) Mid-RTH drop to source='holdover' MUST pause ACTIVE_RTH into STATE_HOLDING after timeout
        _seed_airborne_exec(ex, t=20.0, pos=(4.0, 0.0, -1.05), h=1.05, vio_src="vio", vio_q=95)
        ok, msg = ex.start_rth(20.0, height_m=1.05)
        self.assertTrue(ok, msg)
        t = _enter_offboard(ex, 20.0, pos=(4.0, 0.0, -1.05), h=1.05)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        for _ in range(30):
            t = round(t + 0.05, 4)
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
            ex.update_local_position(t, 4.0, 0.0, -1.05, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.05, dist_bottom_valid=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
            ex.update_battery(t, 16.0, 0.80, cell_count=4, connected=True)
            ex.update_obstacles(t, np.full(oe.OBS_NB, 801, dtype=np.uint16))
            onode.ingest_vio_json(ex, vj_hold, t)
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_HOLDING,
                         "INT-BUG-01: sustained source='holdover' (q=55) failed to pause ACTIVE_RTH!")

        # (b) source='lidar_r2' (corridor lidar-primary) with q=0 MUST stay healthy; source='land' MUST NOT
        ex2 = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_airborne_exec(ex2, t=10.0, pos=(1.0, 0.0, -1.05), h=1.05)
        onode.ingest_vio_json(ex2, {"t": 10.0, "source": "lidar_r2", "q": 0, "lag_ms": 18.0}, 10.0)
        self.assertTrue(ex2.check_entry_ready(10.0)["checks"]["vio_ok"],
                        "source='lidar_r2' corridor lidar lock should stay healthy without OpenVINS q")
        onode.ingest_vio_json(ex2, {"t": 10.1, "source": "land", "q": 100, "lag_ms": 18.0}, 10.1)
        self.assertFalse(ex2.check_entry_ready(10.1)["checks"]["vio_ok"],
                         "source='land' frozen landing latch must not pass vio_ok for active flight")

        # (c) Legacy vio_px4.py schema (no 'source' key, q=90, waiting_fc=False) -> inferred 'vio'
        onode.ingest_vio_json(ex2, {"t": 10.2, "q": 90, "why": "ok", "lag_ms": 22.0, "waiting_fc": False}, 10.2)
        self.assertTrue(ex2.check_entry_ready(10.2)["checks"]["vio_ok"],
                        "vio_px4.py snapshot without 'source' key should infer source='vio' when q=90")
        onode.ingest_vio_json(ex2, {"t": 10.3, "q": 0, "why": "no vio", "waiting_fc": True}, 10.3)
        self.assertFalse(ex2.check_entry_ready(10.3)["checks"]["vio_ok"])

    def test_int_bug02_real_rth_step_exec_survives_rangefinder_dropout_when_ekf_z_valid(self):
        """INT-BUG-02 [P0]:
        OffboardExecutive._build_obs() previously emitted h_valid=lp['dist_bottom_valid'] even when
        current_agl() returned finite EKF AGL (z_valid=True). Real rth.Return.step_exec(obs) ANDs
        obs['h_valid'] into fresh -> a 1-tick rangefinder blink permanently aborted RTH into HOLDING!"""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_airborne_exec(ex, t=10.0, pos=(4.0, 0.0, -1.05), yaw=math.pi, h=1.05)
        ok, msg = ex.start_rth(10.0, height_m=1.05)
        self.assertTrue(ok, msg)
        self.assertIsInstance(ex.rth_ctrl, rth.Return)
        t = _enter_offboard(ex, 10.0, pos=(4.0, 0.0, -1.05), yaw=math.pi, h=1.05)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)

        # Simulate 10 ticks (0.5 s) of MTF-01P rangefinder blink (dist_bottom_valid=False, dist_bottom=NaN)
        # while EKF z_valid=True at z=-0.854 m -> current_agl() = 0.854 + 0.196 = 1.05 m (finite!).
        for _ in range(10):
            t = round(t + 0.05, 4)
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
            ex.update_local_position(t, 4.0, 0.0, -0.854, 0.0, 0.0, 0.0, math.pi,
                                     xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
                                     dist_bottom=oe.NAN, dist_bottom_valid=False)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
            ex.update_battery(t, 16.0, 0.80, cell_count=4, connected=True)
            ex.update_vio(t, quality=95, lag_ms=20.0, source="vio")
            ex.update_obstacles(t, np.full(oe.OBS_NB, 801, dtype=np.uint16))
            ex.step(t)

        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH,
                         "INT-BUG-02: 0.5 s rangefinder blink killed real rth.Return.step_exec (reason=%r)!"
                         % (ex.last_reason,))
        self.assertNotEqual(ex.rth_ctrl.phase, "hold",
                            "INT-BUG-02: rth.Return dropped to hold on valid EKF Z AGL: %r" % (ex.rth_ctrl.reason,))

        # Contrast: if BOTH dist_bottom_valid=False AND z_valid=False, executive MUST FAULT safely
        t = round(t + 0.05, 4)
        ex.update_local_position(t, 4.0, 0.0, -0.854, 0.0, 0.0, 0.0, math.pi,
                                 xy_valid=True, z_valid=False, v_xy_valid=True,
                                 dist_bottom=oe.NAN, dist_bottom_valid=False)
        ex.step(t)
        self.assertEqual(ex.state, oe.STATE_FAULT)

    def test_int_bug03_real_rth_step_exec_no_20hz_event_flood_and_preserves_history(self):
        """INT-BUG-03 [P1]:
        rth.Return.step_exec(obs) previously returned the entire self.events list on every 20 Hz
        tick, causing OffboardExecutive.step() to flood its 64-entry event log with 64 duplicate
        '[rth] ...' strings in 3.2 s and wipe out home capture / mission / battery events."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_airborne_exec(ex, t=10.0, pos=(0.05, 0.0, -1.05), yaw=0.0, h=1.05)
        ok, msg = ex.start_rth(10.0, height_m=1.05, reason="low_battery_auto_rth")
        self.assertTrue(ok, msg)
        t = _enter_offboard(ex, 10.0, pos=(0.05, 0.0, -1.05), yaw=0.0, h=1.05)
        # Force an RTH event via detour / Tier-2 message and run 80 ticks (4.0 s @ 20 Hz)
        ex.rth_ctrl._emit("obstacle detour active")
        for _ in range(80):
            t = round(t + 0.05, 4)
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
            ex.update_local_position(t, 0.05, 0.0, -1.05, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.05, dist_bottom_valid=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
            ex.update_battery(t, 16.0, 0.80, cell_count=4, connected=True)
            ex.update_vio(t, quality=95, lag_ms=20.0, source="vio")
            ex.update_obstacles(t, np.full(oe.OBS_NB, 801, dtype=np.uint16))
            ex.step(t)
            if ex.state == oe.STATE_LANDING:
                break
        detour_logs = [e for e in ex.events if "obstacle detour active" in e]
        self.assertEqual(len(detour_logs), 1,
                         "INT-BUG-03: RTH event spammed %d times into OffboardExecutive.events!" % len(detour_logs))
        # Earlier home capture event must NOT have been flushed out by duplicates
        self.assertTrue(any("home captured" in e for e in ex.events),
                        "INT-BUG-03: home capture audit event was wiped from OffboardExecutive.events!")
        # status()['rth']['events'] still retains the RTH event history for console display
        st = ex.status(t)
        self.assertIn("obstacle detour active", st["rth"]["events"])

    def test_int_bug04_stale_fc_esc_never_resurrected_by_top_level_esc_fields(self):
        """INT-BUG-04 [P1]:
        pos_supervisor.py:5352 writes BOTH fc.esc (with age) AND top-level esc_max_c/esc_temps_c
        for age < 5.0 s. When fc.esc.age = 4.2 s (> max_esc_age_s=3.0 s), ingest_vio_json() cleared
        fc_esc and esc_age_s=0.0, then fell through to top-level vj['esc_temps_c'] with age 0.0 s!"""
        ex = oe.OffboardExecutive(
            oe.ExecConfig(dry_run=False, esc_thermal_gate_enabled=True, max_esc_age_s=3.0),
            transport=oe.MockTransport(),
        )
        _seed_airborne_exec(ex, t=500.0, pos=(1.0, 0.0, -1.05), h=1.05)
        # Exact pos_supervisor.py payload when fc.esc.age = 4.2 s (< 5.0 s -> top-level fields populated!)
        vj = {
            "t": time.time(),
            "source": "vio",
            "q": 95,
            "lag_ms": 18.0,
            "esc_max_c": 112.0,
            "esc_temps_c": [112.0, 109.0, 107.0, 108.0],
            "esc_edt_suspect": False,
            "fc": {
                "esc": {
                    "age": 4.2,
                    "max_c": 112.0,
                    "temps_c": [112.0, 109.0, 107.0, 108.0],
                    "edt_suspect": False,
                }
            },
        }
        onode.ingest_vio_json(ex, vj, 500.0)
        st = ex.status(500.0)
        self.assertIsNone(
            st["safety"]["esc_max_c"],
            "INT-BUG-04: 4.2 s-old stale ESC reading (> 3.0 s max_esc_age_s) was resurrected via top-level "
            "esc_temps_c as 0.0 s fresh (esc_max_c=%r)!" % (st["safety"]["esc_max_c"],),
        )
        self.assertTrue(ex.check_entry_ready(500.0)["checks"]["esc_temp_ok"])

    def test_int_bug05_breadcrumbs_home_anchor_att_forwarding_and_shm_files(self):
        """INT-BUG-05 [P1]:
        (a) default_rth_factory anchors breadcrumbs to home['n'], home['e'] even if breadcrumbs[0] != home.
        (b) pos_supervisor .vio_px4.json att_deg -> OffboardExecutive._build_obs() delivers real
            roll/pitch (rad) into GeneralNavController.step_exec(obs).
        (c) offboard_node.ingest_shm_files() reads real .vio_px4.json + obstacle_px4 .obstacles.json,
            rejects corrupt future wall-clock timestamps, and recovers on -500 s wall-clock jump."""
        # (a) Breadcrumb home anchoring
        home = oe.make_home_record(n=10.0, e=20.0, d=0.0, yaw=0.0, valid=True, source="manual")
        # Breadcrumbs start 1.0 m away from home (e.g. home updated or partial trail)
        ctrl = oe.default_rth_factory(home, breadcrumbs=[(11.0, 20.0), (13.0, 20.0), (15.0, 20.0)], height_m=1.05)
        self.assertIsInstance(ctrl, rth.Return)
        # Index 0 must be home (0, 0) and last breadcrumb must be at (5.0, 0.0) relative to home (10, 20)
        self.assertAlmostEqual(float(ctrl._rel_crumbs[0][0]), 0.0, places=5)
        self.assertAlmostEqual(float(ctrl._rel_crumbs[-1][0]), 5.0, places=5,
                               msg="INT-BUG-05a: breadcrumbs anchored to breadcrumbs[0] instead of home!")

        # (b) Real att_deg forwarding -> _build_obs()['roll'/'pitch']
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_airborne_exec(ex, t=10.0, pos=(1.0, 0.0, -1.05), h=1.05)
        onode.ingest_vio_json(ex, {
            "t": 10.0, "source": "vio", "q": 95, "lag_ms": 15.0, "att_deg": [6.0, -9.0, 30.0],
        }, 10.0)
        obs = ex._build_obs(10.0, 0.05)
        self.assertIn("roll", obs, "INT-BUG-05b: _build_obs() missing 'roll' for GeneralNavController!")
        self.assertIn("pitch", obs, "INT-BUG-05b: _build_obs() missing 'pitch' for GeneralNavController!")
        self.assertAlmostEqual(obs["roll"], math.radians(6.0), places=5)
        self.assertAlmostEqual(obs["pitch"], math.radians(-9.0), places=5)

        # (c) Real /dev/shm file ingestion helper via obstacle_px4.write_state + .vio_px4.json
        self.assertTrue(hasattr(onode, "ingest_shm_files"),
                        "INT-BUG-05c: offboard_node.ingest_shm_files helper not exposed for testing!")
        td = _make_shm_tmpdir()
        try:
            vio_p = os.path.join(td, ".vio_px4.json")
            obs_p = os.path.join(td, ".obstacles.json")
            now_w = time.time()
            with open(vio_p, "w") as f:
                json.dump({"t": now_w, "source": "lidar", "q": 100, "lag_ms": 14.0, "att_deg": [3.0, -4.0, 0.0]}, f)
            bins = np.full(oe.OBS_NB, 420, dtype=np.uint16)
            obx.write_state(obs_p, _obs_state_dict_stub(), bins, True, False)
            last_shm = {"vio_t": 0.0, "obs_t": 0.0}
            got_v, got_o = onode.ingest_shm_files(ex, vio_p, obs_p, t_now=20.0, last_shm=last_shm, now_wall=now_w + 0.02)
            self.assertTrue(got_v and got_o)
            self.assertEqual(ex.status(20.0)["safety"]["vio_source"], "lidar")
            self.assertAlmostEqual(ex.min_obstacle_m(20.0), 4.20, places=2)

            # Corrupt future-stamped .vio_px4.json (+3600 s ahead of wall clock) MUST be rejected
            with open(vio_p, "w") as f:
                json.dump({"t": now_w + 3600.0, "source": "none", "q": 0, "lag_ms": 999.0}, f)
            got_v2, _ = onode.ingest_shm_files(ex, vio_p, obs_p, t_now=20.1, last_shm=last_shm, now_wall=now_w + 0.1)
            self.assertFalse(got_v2, "Future-stamped corrupt .vio_px4.json must be rejected!")
            self.assertEqual(ex.status(20.1)["safety"]["vio_source"], "lidar")

            # Backward wall-clock jump (-500 s) MUST reset last_shm gate and resume ingestion
            with open(vio_p, "w") as f:
                json.dump({"t": now_w - 500.0, "source": "vio", "q": 92, "lag_ms": 16.0}, f)
            got_v3, _ = onode.ingest_shm_files(ex, vio_p, obs_p, t_now=20.2, last_shm=last_shm, now_wall=now_w - 499.98)
            self.assertTrue(got_v3)
            self.assertEqual(ex.status(20.2)["safety"]["vio_source"], "vio")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_int_bug06_mission_nav_backward_clock_jump_rebases_timers(self):
        """INT-BUG-06 [P2]:
        If system clock jumps backward by -500 s during a MissionNav hover task, MissionNav
        must rebase _task_start_t instead of stalling the 1.0 s hover for 501 s!"""
        m = {
            "id": "clk_jump", "name": "clock jump hover",
            "tasks": [{"type": "hover", "duration_s": 1.0, "agl": 1.05, "timeout_s": 10.0}],
        }
        ok, errs, norm = mn.validate_mission(m)
        self.assertTrue(ok, errs)
        nav = mn.MissionNav(norm)
        home = oe.make_home_record(n=0.0, e=0.0, d=0.0, yaw=0.0, valid=True, source="arming")
        bins = np.full(oe.OBS_NB, 801, dtype=np.uint16)

        # Start hover at t=1000.0 s for 0.2 s
        for i in range(4):
            act = nav.step_exec({
                "t": 1000.0 + i * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05),
                "vel_ned": (0.0, 0.0, 0.0), "yaw": 0.0, "h": 1.05, "home": home,
                "bins": bins, "bins_fresh": True, "fresh": True, "pilot_override": False,
            })
            self.assertFalse(act["done"])

        # Clock jumps backward -500 s to t=500.0 s -> run 1.5 s (30 ticks): hover MUST complete!
        completed = False
        for i in range(30):
            act = nav.step_exec({
                "t": 500.0 + i * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05),
                "vel_ned": (0.0, 0.0, 0.0), "yaw": 0.0, "h": 1.05, "home": home,
                "bins": bins, "bins_fresh": True, "fresh": True, "pilot_override": False,
            })
            if act["done"]:
                completed = True
                break
        self.assertTrue(completed,
                        "INT-BUG-06: MissionNav hover stalled after -500 s backward clock jump!")

    def test_int_bug07_mission_nav_lateral_detour_and_180deg_turn_no_false_deadlock(self):
        """INT-BUG-07 (#167/#168):
        (a) U-trap lateral detour around a pocket wall reduces A* path length and displaces > 2 m
            while straight-line Euclidean dist_goal barely shrinks -> MUST NOT false-deadlock.
        (b) Two-leg cluttered return: after reaching leg 1 facing ~0 deg, leg 2 requires a smooth
            ~165 deg monotonic turn at 18 deg/s (~9 s) into a pre-mapped detour -> MUST NOT false-deadlock.
        (c) Genuine stuck/oscillating pocket with ~0 net displacement MUST STILL deadlock cleanly."""
        # (a) U-shaped pocket (matches rl_px4_sitl_bench u_trap_detour)
        boxes_u = [
            (2.85, 3.15, -1.55, 1.55),   # back wall
            (1.60, 3.00, -1.60, -1.30),  # west wing
            (1.60, 3.00, 1.30, 1.60),    # east wing
            (5.32, 5.88, 2.82, 3.38),    # east bypass pillar
        ]
        room_half = 8.0
        m_u = {
            "id": "u_trap", "name": "U-trap lateral detour",
            "tasks": [{"type": "goto", "frame": "home", "n": 6.8, "e": 0.0, "agl": 1.05,
                       "speed_ms": 0.65, "accept_radius_m": 0.35, "abort_policy": "hold", "timeout_s": 55.0}],
        }
        ok, errs, norm_u = mn.validate_mission(m_u)
        self.assertTrue(ok, errs)
        nav_u = mn.MissionNav(norm_u)
        home = oe.make_home_record(n=0.0, e=0.0, d=0.0, yaw=0.0, valid=True, source="arming")
        pos = np.array([0.0, 0.0, -1.05], dtype=np.float64)
        vel = np.zeros(3, dtype=np.float64)
        yaw = 0.0
        dt = 0.05
        done_u = False
        reason_u = ""
        for k in range(1000):  # 50 s
            t = round(k * dt, 4)
            ranges, a0, da = _raycast_room_scan(pos[:2], yaw, boxes=boxes_u, room_half=room_half)
            bins = obx.merge(obx.lidar_bins(ranges, a0, da, 0.0, 0.0, 1.05), None)
            act = nav_u.step_exec({
                "t": t, "dt": dt, "pos_ned": tuple(pos), "vel_ned": tuple(vel),
                "yaw": yaw, "h": 1.05, "home": home, "bins": bins, "bins_fresh": True,
                "fresh": True, "pilot_override": False,
            })
            if act["done"]:
                done_u = True
                break
            if act["request_hold"]:
                reason_u = act["reason"]
                break
            v_des = np.array([act["vn"], act["ve"], act["vd"]], dtype=np.float64)
            vel = vel + (v_des - vel) * (dt / 0.25)
            pos = pos + vel * dt
            yaw = oe.wrap_pi(yaw + act["yaw_rate"] * dt)
        self.assertTrue(done_u,
                        "INT-BUG-07a: MissionNav falsely aborted lateral U-trap detour (reason=%r, pos=%s)!"
                        % (reason_u, np.round(pos[:2], 2)))

        # (b) Two-leg cluttered return (leg 1 maps clutter -> leg 2 needs ~165 deg monotonic turn into detour)
        boxes_r = [
            (2.2, 2.9, -0.4, 0.7),
            (3.8, 4.4, -1.4, -0.2),
        ]
        m_r = {
            "id": "rev_turn", "name": "2-leg cluttered return",
            "tasks": [
                {"type": "goto", "frame": "home", "n": 6.0, "e": 0.4, "agl": 1.05,
                 "speed_ms": 0.65, "yaw_rate_deg_s": 18.0, "accept_radius_m": 0.35,
                 "abort_policy": "hold", "timeout_s": 55.0},
                {"type": "goto", "frame": "home", "n": 0.0, "e": 0.0, "agl": 1.05,
                 "speed_ms": 0.65, "yaw_rate_deg_s": 18.0, "accept_radius_m": 0.35,
                 "abort_policy": "hold", "timeout_s": 55.0},
            ],
        }
        ok, errs, norm_r = mn.validate_mission(m_r)
        self.assertTrue(ok, errs)
        nav_r = mn.MissionNav(norm_r)
        pos = np.array([0.0, 0.0, -1.05], dtype=np.float64)
        vel = np.zeros(3, dtype=np.float64)
        yaw = 0.0
        done_r = False
        reason_r = ""
        for k in range(1400):  # 70 s
            t = round(k * dt, 4)
            ranges, a0, da = _raycast_room_scan(pos[:2], yaw, boxes=boxes_r, room_half=room_half)
            bins = obx.merge(obx.lidar_bins(ranges, a0, da, 0.0, 0.0, 1.05), None)
            act = nav_r.step_exec({
                "t": t, "dt": dt, "pos_ned": tuple(pos), "vel_ned": tuple(vel),
                "yaw": yaw, "h": 1.05, "home": home, "bins": bins, "bins_fresh": True,
                "fresh": True, "pilot_override": False,
            })
            if act["done"]:
                done_r = True
                break
            if act["request_hold"]:
                reason_r = act["reason"]
                break
            v_des = np.array([act["vn"], act["ve"], act["vd"]], dtype=np.float64)
            vel = vel + (v_des - vel) * (dt / 0.25)
            pos = pos + vel * dt
            yaw = oe.wrap_pi(yaw + act["yaw_rate"] * dt)
        self.assertTrue(done_r,
                        "INT-BUG-07b: MissionNav falsely deadlocked on 2-leg cluttered return (reason=%r)!"
                        % (reason_r,))

        # (c) Genuine oscillation / zero net displacement (A* path exists, drone wiggles +-0.10 m in place)
        # MUST still trigger navigation deadlock within deadlock_window_s!
        nav_d = mn.MissionNav(norm_u, planner_cfg=mn.PlannerConfig(deadlock_window_s=4.0, patience_s=8.0))
        deadlocked = False
        for k in range(240):  # 12 s = 3x deadlock_window_s
            t = round(k * dt, 4)
            e_wig = 0.10 * math.sin(2.0 * t)
            yaw_osc = math.radians(15.0 if (int(t / 1.5) % 2 == 0) else 0.0)
            ranges, a0, da = _raycast_room_scan((0.0, e_wig), yaw_osc, boxes=boxes_u, room_half=room_half)
            bins_osc = obx.merge(obx.lidar_bins(ranges, a0, da, 0.0, 0.0, 1.05), None)
            act = nav_d.step_exec({
                "t": t, "dt": dt, "pos_ned": (0.0, e_wig, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": yaw_osc, "h": 1.05,
                "home": home, "bins": bins_osc, "bins_fresh": True, "fresh": True, "pilot_override": False,
            })
            if act["request_hold"] and "deadlock" in act["reason"]:
                deadlocked = True
                break
        self.assertTrue(deadlocked, "Genuine zero-progress oscillation must still trigger navigation deadlock!")


# ==============================================================================
# 2. Full End-to-End Integrated Autonomy Chain (#165 Hero Scenario)
# ==============================================================================

class TestFullEndToEndAutonomyChain(unittest.TestCase):
    """Closed-loop full-stack autonomy verification:
    MissionNav -> mid-flight VIO loss -> lidar-primary continue -> low-bat auto-RTH handoff
    -> real rth.Return.step_exec(obs) -> no-tag lidar landing -> 0.000 s pilot override."""

    def test_mission_vio_loss_lidar_continue_low_bat_rth_notag_tier2_land(self):
        """Full closed-loop scenario with real PositionSupervisor, real obstacle_px4 72-bin pipeline,
        live 127.0.0.1 offboard_node HTTP IPC + bench_ctl.proxy_offboard, MissionNav, and real rth.Return."""
        td = _make_shm_tmpdir("e2e_chain_")
        srv = None
        try:
            vio_p = os.path.join(td, ".vio_px4.json")
            obs_p = os.path.join(td, ".obstacles.json")
            off_p = os.path.join(td, ".offboard.json")

            # Room: 18 x 18 m with a central 0.8 x 0.8 m pillar off-axis at N in [2.3, 3.1], E in [0.6, 1.4]
            boxes = [(2.3, 3.1, 0.6, 1.4)]
            room_half = 9.0

            sim_t = [10.0]
            cfg = oe.ExecConfig(
                dry_run=False,
                prestream_s=2.0,
                vio_drop_timeout_s=4.0,
                low_bat_rth_v_cell=3.60,
                crit_bat_land_v_cell=3.40,
                bat_debounce_s=2.0,
                bat_ema_tau_s=0.3,
            )
            tr = oe.MockTransport()
            ex = oe.OffboardExecutive(config=cfg, transport=tr)
            bridge = onode.CommandBridge(ex, lambda: sim_t[0])
            srv = onode.start_ipc_server(bridge, host="127.0.0.1", port=0)
            ipc_url = "http://127.0.0.1:%d" % srv.server_port

            # Real PositionSupervisor + real obstacle_px4 filter
            sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=True, allow_vio=True, holdover_s=2.5)
            obs_filt = obx.ObstacleFilter(max_cm=800, alpha=0.5, hold_s=0.3, release_cms=300.0)
            obs_st = _obs_state_dict_stub()
            last_shm = {"vio_t": 0.0, "obs_t": 0.0}

            # Drone physical state (NED)
            pos = np.array([0.0, 0.0, -1.05], dtype=np.float64)
            vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            yaw = 0.0
            roll, pitch = 0.0, 0.0
            nav = oe.NAV_POSCTL
            armed = oe.ARMING_STATE_ARMED
            landed = False
            v_bat = 16.2  # 4S = 4.05 V/cell

            # 1. Arm on ground -> capture home at (0, 0, 0, yaw=0) -> climb to 1.05 m
            ranges0, a0, da = _raycast_room_scan((0.0, 0.0), 0.0, boxes=boxes, room_half=room_half)
            bins0 = obx.merge(obx.lidar_bins(ranges0, a0, da, 0.0, 0.0, 1.05), None)
            _seed_airborne_exec(ex, t=sim_t[0], pos=tuple(pos), yaw=yaw, h=1.05, bins=bins0, v_bat=v_bat)

            # Warm up real PositionSupervisor with both VIO & rank-3 lidar lock
            cov = [0.0025] * 36
            for k in range(12):
                tk = round(sim_t[0] - 1.2 + k * 0.1, 3)
                q_att = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
                sup.on_ekf_att(tk, q_att)
                sup.on_ekf_lpos(tk, pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, hagl=1.05, hagl_valid=True, xy_valid=True)
                sup.on_vio_pose(tk, (pos[0], -pos[1], -pos[2]), (0.0, 0.0, 0.0, 1.0), cov, tk)
                sup.on_features("msckf", 18, tk)
                sup.on_features("slam", 12, tk)
                # Map frame = NWU (x=N, y=-E, yaw=-yaw_ned)
                sup.on_lidar_fix(tk, [pos[0], -pos[1], -yaw], 3, 0.92, 90, now=tk, lxy=[25.0, 22.0], thr=8.0)
                sup.step(tk)
            self.assertIn(sup.active_source, ("lidar", "vio"))

            # 2. Upload & start outbound mission via bench_ctl.proxy_offboard -> live 127.0.0.1 HTTP IPC
            mission = {
                "id": "e2e_v1", "name": "E2E Autonomy Chain",
                "tasks": [
                    {"type": "goto", "frame": "home", "n": 5.5, "e": 0.0, "agl": 1.05,
                     "speed_ms": 0.70, "accept_radius_m": 0.30, "timeout_s": 40.0},
                    {"type": "hover", "duration_s": 10.0, "agl": 1.05, "timeout_s": 20.0},
                ],
            }
            c_up, r_up = bench_ctl.proxy_offboard("/mission/upload", {"mission": mission}, base_url=ipc_url)
            self.assertEqual(c_up, 200, r_up)
            self.assertTrue(r_up["ok"])

            c_st, r_st = bench_ctl.proxy_offboard("/mission/start", {}, base_url=ipc_url)
            self.assertEqual(c_st, 200, r_st)
            self.assertEqual(r_st["state"], oe.STATE_ENTERING)

            # Closed-loop simulation at 20 Hz
            dt = 0.05
            vio_alive = True
            vio_lost_t = None
            lidar_continue_s = 0.0
            rth_handoff_t = None
            rth_modes_before_handoff = 0
            min_clearance = 99.0
            min_h_during_notag_hover = 99.0
            range_blink_done = False
            offboard_acked = False

            for step_i in range(2000):  # up to 100 s simulated flight
                sim_t[0] = round(sim_t[0] + dt, 4)
                t = sim_t[0]
                now_wall = time.time()
                h = max(0.05, -float(pos[2]))

                # Raycast room + pillar -> real obstacle_px4 pipeline -> atomic .obstacles.json
                ranges, a0, da = _raycast_room_scan(pos[:2], yaw, boxes=boxes, room_half=room_half)
                lid_b = obx.lidar_bins(ranges, a0, da, roll, pitch, h)
                merged = obs_filt.update(obx.merge(lid_b, None), yaw, t)
                if step_i % 2 == 0:
                    obx.write_state(obs_p, obs_st, merged, True, False)

                # Step real PositionSupervisor at 10 Hz -> atomic .vio_px4.json
                if step_i % 2 == 0:
                    q_att = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
                    sup.on_ekf_att(t, q_att)
                    sup.on_ekf_lpos(t, pos[0], pos[1], pos[2], vel[0], vel[1], vel[2],
                                    hagl=h, hagl_valid=True, xy_valid=True)
                    if vio_alive:
                        # PoseWithCovarianceStamped is NWU (x=N, y=-E, z=-D)
                        cy, sy = math.cos(-yaw * 0.5), math.sin(-yaw * 0.5)
                        sup.on_vio_pose(t, (pos[0], -pos[1], -pos[2]), (0.0, 0.0, sy, cy), cov, t)
                        sup.on_features("msckf", 18, t)
                        sup.on_features("slam", 12, t)
                    # Lidar rank-3 lock remains active throughout VIO blackout!
                    sup.on_lidar_fix(t, [pos[0], -pos[1], -yaw], 3, 0.90, 88, now=t, lxy=[25.0, 22.0], thr=8.0)
                    sup.step(t)
                    vj = _build_vio_json_from_supervisor(sup, now_wall=now_wall, roll=roll, pitch=pitch, yaw=yaw)
                    tmp_v = vio_p + ".tmp"
                    with open(tmp_v, "w") as f:
                        json.dump(vj, f, allow_nan=False)
                    os.replace(tmp_v, vio_p)

                # Trigger mid-flight VIO loss once drone reaches N >= 1.2 m in ACTIVE_MISSION
                if vio_alive and ex.state == oe.STATE_ACTIVE_MISSION and pos[0] >= 1.2:
                    vio_alive = False
                    vio_lost_t = t

                # Track continuous lidar-primary flight past vio_drop_timeout_s (4.0 s)!
                if (not vio_alive and ex.state == oe.STATE_ACTIVE_MISSION
                        and sup.active_source == "lidar" and rth_handoff_t is None):
                    lidar_continue_s = t - vio_lost_t

                # After >= 5.0 s (> vio_drop_timeout_s=4.0 s) of lidar-primary mission flight,
                # sag battery to 3.55 V/cell (14.2 V on 4S) to trigger low-bat auto-RTH handoff!
                if lidar_continue_s >= 5.0 and rth_handoff_t is None:
                    v_bat = 14.20  # 3.55 V/cell <= 3.60 V/cell

                # Inject a transient 0.4 s rangefinder blink during ACTIVE_RTH (tests INT-BUG-02 live!)
                db_valid = True
                if ex.state == oe.STATE_ACTIVE_RTH and rth_handoff_t is not None:
                    if 1.0 <= (t - rth_handoff_t) <= 1.4:
                        db_valid = False
                        range_blink_done = True

                with bridge.lock:
                    onode.ingest_shm_files(ex, vio_p, obs_p, t_now=t, last_shm=last_shm, now_wall=now_wall)
                    ex.update_status(t, armed, nav)
                    ex.update_land_detected(t, landed=landed, ground_contact=landed)
                    ex.update_local_position(
                        t, pos[0], pos[1], pos[2], vel[0], vel[1], vel[2], yaw,
                        dist_bottom=h if db_valid else oe.NAN, dist_bottom_valid=db_valid,
                    )
                    ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6, sticks_moving=False)
                    ex.update_battery(t, voltage_v=v_bat, remaining=0.25 if v_bat > 15 else 0.14,
                                      cell_count=4, current_a=14.0, connected=True, warning=0)
                    # Provide Tier-2 lidar-map home offset during RTH (no AprilTag pad: pad_fix=None!)
                    if ex.state == oe.STATE_ACTIVE_RTH:
                        ex.update_rth_perception(
                            mapped=(float(ex.home["n"] - pos[0]), float(ex.home["e"] - pos[1])),
                            pad_fix=None, overhead_clear=False, t=t,
                        )
                    prev_state = ex.state
                    n_cmd_before = len(tr.commands)
                    st = ex.step(t)

                # Detect seamless Mission -> RTH handoff
                if prev_state == oe.STATE_ACTIVE_MISSION and ex.state == oe.STATE_ACTIVE_RTH:
                    rth_handoff_t = t
                    rth_modes_before_handoff = len(tr.commands)
                    # Must instantiate real rth.Return (step_exec directly), NOT LegacyRthAdapter
                    self.assertIsInstance(ex.rth_ctrl, rth.Return)
                    self.assertGreaterEqual(len(ex.rth_ctrl._rel_crumbs), 3)
                    # Seamless handoff must NOT send any extra DO_SET_MODE command!
                    self.assertEqual(len(tr.commands), n_cmd_before)

                # Handle PX4 mode-switch commands from OffboardExecutive
                if len(tr.commands) > n_cmd_before:
                    cmd = tr.commands[-1]
                    self.assertNotEqual(cmd["command"], oe.CMD_COMPONENT_ARM_DISARM)
                    if cmd["command"] == oe.CMD_DO_SET_MODE:
                        p1, p2, p3 = cmd["params"][:3]
                        if (p1, p2) == (1.0, 6.0) and not offboard_acked:
                            with bridge.lock:
                                ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                            nav = oe.NAV_OFFBOARD
                            offboard_acked = True
                        elif (p1, p2, p3) == (1.0, 4.0, 6.0):
                            nav = oe.NAV_AUTO_LAND

                # Track minimum height during no-tag acquire/descend (must never hover < 0.55 m!)
                if ex.state == oe.STATE_ACTIVE_RTH and ex.rth_ctrl is not None:
                    if ex.rth_ctrl.phase in ("acquire", "descend"):
                        min_h_during_notag_hover = min(min_h_during_notag_hover, h)

                # Advance drone kinematics from last emitted setpoint or AUTO_LAND
                if nav == oe.NAV_AUTO_LAND:
                    vel[:] = (0.0, 0.0, 0.30)
                    pos = pos + vel * dt
                    if pos[2] >= -0.196:
                        pos[2] = -0.196
                        vel[:] = 0.0
                        landed = True
                elif tr.setpoints and tr.setpoints[-1]["t"] == t:
                    sp = tr.setpoints[-1]
                    if sp["vel_ned"] is not None:
                        v_des = np.array(sp["vel_ned"], dtype=np.float64)
                    else:
                        v_des = np.zeros(3, dtype=np.float64)
                    alpha = dt / 0.25
                    acc = (v_des - vel) / 0.25
                    vel = vel + (v_des - vel) * alpha
                    pos = pos + vel * dt
                    if sp["yawspeed"] is not None:
                        yaw = oe.wrap_pi(yaw + float(sp["yawspeed"]) * dt)
                    # Body tilt proportional to NED accel rotated into FRD
                    an_b = math.cos(yaw) * acc[0] + math.sin(yaw) * acc[1]
                    ae_b = -math.sin(yaw) * acc[0] + math.cos(yaw) * acc[1]
                    pitch = max(-0.25, min(0.25, -an_b / 9.81))
                    roll = max(-0.25, min(0.25, ae_b / 9.81))

                min_clearance = min(min_clearance, _min_clearance_to_room(pos[:2], boxes=boxes, room_half=room_half))

                if ex.state == oe.STATE_IDLE and rth_handoff_t is not None:
                    # Verify atomic .offboard.json write & strict JSON round-trip
                    self.assertTrue(oe.write_status_atomic(off_p, st))
                    with open(off_p, "r") as f:
                        disk_st = _strict_json_loads(f.read())
                    self.assertEqual(disk_st["state"], oe.STATE_IDLE)
                    break

            # Final end-to-end assertions
            self.assertIsNotNone(vio_lost_t, "VIO loss never triggered!")
            self.assertGreaterEqual(lidar_continue_s, 5.0,
                                    "Mission did not continue on lidar-primary past 4.0 s VIO dropout!")
            self.assertIsNotNone(rth_handoff_t, "Low-battery auto-RTH handoff never triggered!")
            self.assertTrue(range_blink_done, "Transient rangefinder blink during RTH never ran!")
            self.assertEqual(ex.state, oe.STATE_IDLE,
                             "RTH no-tag landing did not complete to STATE_IDLE (ended in %s: %s, rth=%s)"
                             % (ex.state, ex.last_reason, ex.rth_ctrl.phase if ex.rth_ctrl else None))
            self.assertEqual(ex.status(sim_t[0])["rth"]["landing_tier"], "map")
            self.assertGreaterEqual(min_h_during_notag_hover, 0.55,
                                    "No-tag Tier-2 RTH hovered below 0.55 m optical-flow floor (%.3f m)!"
                                    % min_h_during_notag_hover)
            self.assertGreaterEqual(min_clearance, 0.40,
                                    "Obstacle clearance violated swept radius 0.40 m (min=%.3f m)!" % min_clearance)
            land_err = math.hypot(pos[0] - ex.home["n"], pos[1] - ex.home["e"])
            self.assertLessEqual(land_err, 0.25, "No-tag landing error %.3f m > 0.25 m!" % land_err)
            _assert_no_arm_and_strict_json(self, ex, sim_t[0])
            # Verify no 20 Hz event flood occurred across the entire 60+ s flight
            rth_map_ev = [e for e in ex.events if "Landing at lidar-map home" in e]
            self.assertLessEqual(len(rth_map_ev), 1)
            # Only 2 DO_SET_MODE commands total (Offboard entry + AUTO_LAND; zero extra on seamless handoff!)
            self.assertEqual(rth_modes_before_handoff, 1)
            self.assertEqual(len(tr.commands), 2)
        finally:
            if srv is not None:
                srv.shutdown()
                srv.server_close()
            shutil.rmtree(td, ignore_errors=True)

    def test_notag_tier3_ekf_clear_landing_and_obstructed_table_refusal(self):
        """(a) No AprilTag & no lidar-map (fix=None, mapped=None) over verified-clear 360-deg home spot
        -> real rth.Return.step_exec commits Tier-3 AUTO_LAND at h >= 0.55 m without low hover.
        (b) Same spot obstructed by a low table merged via obstacle_px4.merge(lidar, depth) ->
        real rth.Return.step_exec refuses AUTO_LAND and enters safe STATE_HOLDING."""
        # (a) Clear spot -> Tier-3 ekf_clear AUTO_LAND
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_airborne_exec(ex, t=10.0, pos=(0.08, -0.05, -1.05), yaw=0.0, h=1.05)
        ok, msg = ex.start_rth(10.0, height_m=1.05)
        self.assertTrue(ok, msg)
        t = _enter_offboard(ex, 10.0, pos=(0.08, -0.05, -1.05), yaw=0.0, h=1.05)
        pos = np.array([0.08, -0.05, -1.05], dtype=np.float64)
        min_h = 99.0
        for _ in range(200):
            t = round(t + 0.05, 4)
            h = -float(pos[2])
            min_h = min(min_h, h)
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
            ex.update_local_position(t, pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 0.0, dist_bottom=h, dist_bottom_valid=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
            ex.update_battery(t, 16.0, 0.80, cell_count=4, connected=True)
            ex.update_vio(t, quality=100, lag_ms=15.0, source="lidar")
            ex.update_obstacles(t, np.full(oe.OBS_NB, 801, dtype=np.uint16))
            ex.update_rth_perception(mapped=None, pad_fix=None, overhead_clear=False, t=t)
            st = ex.step(t)
            if ex.state == oe.STATE_LANDING:
                break
            if ex.transport.setpoints:
                v = ex.transport.setpoints[-1]["vel_ned"]
                if v is not None:
                    pos = pos + np.array(v, dtype=np.float64) * 0.05
        self.assertEqual(ex.state, oe.STATE_LANDING, "Tier-3 no-tag clear landing did not trigger AUTO_LAND!")
        self.assertEqual(st["rth"]["landing_tier"], "ekf_clear")
        self.assertGreaterEqual(min_h, 0.55)
        self.assertTrue(any(c["command"] == oe.CMD_DO_SET_MODE and c["params"][:3] == (1.0, 4.0, 6.0)
                            for c in ex.transport.commands))

        # (b) Obstructed spot (low 0.65 m table seen by forward depth bin -> obstacle_px4.merge) -> HOLD, no AUTO_LAND
        ex_b = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_airborne_exec(ex_b, t=10.0, pos=(0.05, 0.0, -1.05), yaw=0.0, h=1.05)
        ok, msg = ex_b.start_rth(10.0, height_m=1.05)
        self.assertTrue(ok, msg)
        tb = _enter_offboard(ex_b, 10.0, pos=(0.05, 0.0, -1.05), yaw=0.0, h=1.05)
        lid_clear = np.full(oe.OBS_NB, 801, dtype=np.int64)
        dep_table = np.full(oe.OBS_NB, obx.UNKNOWN, dtype=np.int64)
        dep_table[0:4] = 80  # 0.80 m < standoff_m (1.00 m) table edge!
        merged_obs = obx.merge(lid_clear, dep_table)
        for _ in range(400):         # waits spot_block_hold_s (15 s) for the way to clear, then holds
            tb = round(tb + 0.05, 4)
            ex_b.update_status(tb, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
            ex_b.update_local_position(tb, 0.05, 0.0, -1.05, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.05, dist_bottom_valid=True)
            ex_b.update_rc(tb, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
            ex_b.update_battery(tb, 16.0, 0.80, cell_count=4, connected=True)
            ex_b.update_vio(tb, quality=100, lag_ms=15.0, source="lidar")
            ex_b.update_obstacles(tb, merged_obs)
            ex_b.update_rth_perception(mapped=None, pad_fix=None, overhead_clear=False, t=tb)
            ex_b.step(tb)
            if ex_b.state == oe.STATE_HOLDING:
                break
        self.assertEqual(ex_b.state, oe.STATE_HOLDING,
                         "Obstructed home spot must enter STATE_HOLDING (got %s)" % ex_b.state)
        self.assertFalse(any(c["command"] == oe.CMD_DO_SET_MODE and c["params"][:3] == (1.0, 4.0, 6.0)
                             for c in ex_b.transport.commands),
                         "AUTO_LAND must NEVER be commanded onto an obstructed spot!")

    def test_zero_latency_pilot_override_from_all_active_states(self):
        """0.000 s (same-tick) pilot override cancels immediately from EVERY active state
        (ENTERING, ACTIVE_MISSION [MissionNav & GeneralNavController], ACTIVE_RTH [rth.Return],
        HOLDING, LANDING) with ZERO setpoints/commands emitted on or after the override tick."""
        m_ok, _, m_norm = mn.validate_mission({
            "id": "ov_m", "name": "ov", "tasks": [{"type": "goto", "frame": "home", "n": 5.0, "e": 0.0, "agl": 1.05}],
        })
        self.assertTrue(m_ok)

        cases = [
            ("ENTERING_stick_deflect", "entering", "stick"),
            ("ACTIVE_MISSION_MissionNav_stick_rate", "mission_nav", "rate"),
            ("ACTIVE_MISSION_GeneralNav_sticks_moving", "general_nav", "sticks_moving"),
            ("ACTIVE_RTH_Return_sb_flip", "rth", "sb"),
            ("HOLDING_mode_exit", "holding", "mode"),
            ("LANDING_pre_ack_stick", "landing_pre", "stick"),
            ("LANDING_post_ack_mode_exit", "landing_post", "mode_land"),
        ]
        for label, setup_kind, trig_kind in cases:
            with self.subTest(case=label):
                cfg = oe.ExecConfig(dry_run=False, sb_aux_index=1)
                ex = oe.OffboardExecutive(cfg, transport=oe.MockTransport())
                _seed_airborne_exec(ex, t=10.0, pos=(2.0, 0.0, -1.05), h=1.05)
                t = 10.0
                if setup_kind == "entering":
                    ok, msg = ex.start_mission(t, mn.MissionNav(m_norm))
                    self.assertTrue(ok, msg)
                    t = 10.05
                    ex.step(t)
                    self.assertEqual(ex.state, oe.STATE_ENTERING)
                elif setup_kind == "mission_nav":
                    ok, msg = ex.start_mission(t, mn.MissionNav(m_norm))
                    self.assertTrue(ok, msg)
                    t = _enter_offboard(ex, t, pos=(2.0, 0.0, -1.05), h=1.05)
                    self.assertEqual(ex.state, oe.STATE_ACTIVE_MISSION)
                elif setup_kind == "general_nav":
                    ctl = rp.GeneralNavController(POLICY_RUN_V2, [(6.0, 0.0)], vmax=0.85, target_h=1.05, use_shield=True)
                    ok, msg = ex.start_mission(t, ctl)
                    self.assertTrue(ok, msg)
                    t = _enter_offboard(ex, t, pos=(2.0, 0.0, -1.05), h=1.05)
                    self.assertEqual(ex.state, oe.STATE_ACTIVE_MISSION)
                elif setup_kind == "rth":
                    ok, msg = ex.start_rth(t, height_m=1.05)
                    self.assertTrue(ok, msg)
                    t = _enter_offboard(ex, t, pos=(2.0, 0.0, -1.05), h=1.05)
                    self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
                elif setup_kind == "holding":
                    ok, msg = ex.start_mission(t, mn.MissionNav(m_norm))
                    self.assertTrue(ok, msg)
                    t = _enter_offboard(ex, t, pos=(2.0, 0.0, -1.05), h=1.05)
                    ok_p, _ = ex.pause_mission(t)
                    self.assertTrue(ok_p)
                    self.assertEqual(ex.state, oe.STATE_HOLDING)
                elif setup_kind in ("landing_pre", "landing_post"):
                    ok, msg = ex.start_rth(t, height_m=1.05)
                    self.assertTrue(ok, msg)
                    t = _enter_offboard(ex, t, pos=(0.05, 0.0, -1.05), h=1.05)
                    ex._initiate_landing(t, "test_land")
                    self.assertEqual(ex.state, oe.STATE_LANDING)
                    if setup_kind == "landing_post":
                        t = round(t + 0.05, 4)
                        ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_AUTO_LAND)
                        ex.step(t)
                        self.assertTrue(ex._land_accepted)

                # Snapshot transport counts BEFORE the override tick
                sp_before = len(ex.transport.setpoints)
                md_before = len(ex.transport.modes)
                cmd_before = len(ex.transport.commands)

                # Apply trigger at t_ov
                t_ov = round(t + 0.05, 4)
                nav_now = oe.NAV_POSCTL if setup_kind == "entering" else (
                    oe.NAV_AUTO_LAND if setup_kind == "landing_post" else oe.NAV_OFFBOARD
                )
                if trig_kind == "stick":
                    ex.update_rc(t_ov, 0.25, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
                elif trig_kind == "rate":
                    # Fast 1-tick stick rate (0.0 -> 0.15 in 0.05 s = 3.0/s >= 1.0/s)
                    ex.update_rc(t_ov, 0.15, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
                elif trig_kind == "sticks_moving":
                    ex.update_rc(t_ov, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6, sticks_moving=True)
                elif trig_kind == "sb":
                    ex.update_rc(t_ov, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                elif trig_kind in ("mode", "mode_land"):
                    nav_now = oe.NAV_POSCTL
                ex.update_status(t_ov, oe.ARMING_STATE_ARMED, nav_now)
                st_ov = ex.step(t_ov)

                # STRICT 0.000 s (same-tick) cancellation & zero emission invariant
                self.assertEqual(ex.state, oe.STATE_CANCELLED, "%s failed 0.000 s cancel!" % label)
                self.assertTrue(st_ov["safety"]["pilot_override"])
                self.assertEqual(len(ex.transport.setpoints), sp_before,
                                 "%s emitted a setpoint on override tick!" % label)
                self.assertEqual(len(ex.transport.modes), md_before)
                # 2026-12-19: a stick takeover still in Offboard sends one DO_SET_MODE Position; an SB flip,
                # a mode change or a takeover outside Offboard sends nothing.
                n_mode = 1 if (nav_now == oe.NAV_OFFBOARD and trig_kind in ("stick", "rate", "sticks_moving")) else 0
                self.assertEqual([(c["command"], tuple(c["params"][:3])) for c in ex.transport.commands[cmd_before:]],
                                 [(oe.CMD_DO_SET_MODE, oe.PX4_MODE_POSCTL)] * n_mode, label)
                cmd_before += n_mode

                # Subsequent 20 ticks (1.0 s) stay silent even if sticks re-center
                for k in range(20):
                    tk = round(t_ov + (k + 1) * 0.05, 4)
                    ex.update_status(tk, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
                    ex.update_rc(tk, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
                    ex.step(tk)
                self.assertEqual(ex.state, oe.STATE_CANCELLED)
                self.assertEqual(len(ex.transport.setpoints), sp_before)
                self.assertEqual(len(ex.transport.commands), cmd_before)
                # Controller itself latched cancelled
                if ex.mission_ctrl is not None:
                    self.assertTrue(getattr(ex.mission_ctrl, "cancelled", False))
                if ex.rth_ctrl is not None:
                    self.assertEqual(ex.rth_ctrl.phase, "cancel")
                ok_res, _ = ex.resume_mission(t_ov + 1.1)
                self.assertFalse(ok_res)


# ==============================================================================
# 3. GeneralNavController + SafetyShield (Both Policies) inside OffboardExecutive
# ==============================================================================

class TestGeneralNavControllerIntegration(unittest.TestCase):
    """End-to-end integration of GeneralNavController + SafetyShield inside OffboardExecutive
    for BOTH rl/general_nav_policy.npz (90M) and run_v2/rd_nav_policy.npz (200M)."""

    def test_both_rl_policies_closed_loop_with_safety_shield_and_obstacle_px4(self):
        """Both RL policies fly closed-loop through OffboardExecutive + obstacle_px4 72-bin contract
        + pos_supervisor att_deg roll/pitch around an interior obstacle to goal completion, and
        run_v2_200m additionally clears a hard dead-center symmetric pillar under 0.92 m SafetyShield."""
        room_half = 8.0
        scenarios = [
            ("baseline_90m_pillar", POLICY_BASELINE, [(2.1, 2.9, 0.35, 1.15)]),
            ("run_v2_200m_pillar", POLICY_RUN_V2, [(2.1, 2.9, 0.35, 1.15)]),
            ("run_v2_200m_dead_center_pillar", POLICY_RUN_V2, [(2.1, 2.9, -0.35, 0.35)]),
        ]
        for name, p_path, boxes in scenarios:
            with self.subTest(scenario=name):
                self.assertTrue(os.path.isfile(p_path), "Missing policy file: %s" % p_path)
                cfg = oe.ExecConfig(dry_run=False, max_xy_vel_ms=0.85, hard_stop_obs_m=0.70, slowdown_obs_m=1.40)
                ex = oe.OffboardExecutive(cfg, transport=oe.MockTransport())
                obs_filt = obx.ObstacleFilter(max_cm=800, alpha=0.5, hold_s=0.25, release_cms=300.0)

                pos = np.array([0.0, 0.0, -1.05], dtype=np.float64)
                vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                yaw, roll, pitch = 0.0, 0.0, 0.0
                r0, a0, da = _raycast_room_scan(pos[:2], yaw, boxes=boxes, room_half=room_half)
                b0 = obx.merge(obx.lidar_bins(r0, a0, da, 0.0, 0.0, 1.05), None)
                _seed_airborne_exec(ex, t=10.0, pos=tuple(pos), yaw=yaw, h=1.05, bins=b0)

                ctl = rp.GeneralNavController(
                    p_path, [(5.0, 0.0)], vmax=0.85, target_h=1.05, use_shield=True,
                    shield_kw={"hard_standoff": 0.92, "soft_inflation": 1.62},
                )
                ok, msg = ex.start_mission(10.0, ctl)
                self.assertTrue(ok, msg)
                t = _enter_offboard(ex, 10.0, pos=tuple(pos), yaw=yaw, h=1.05, bins=b0)
                self.assertEqual(ex.state, oe.STATE_ACTIVE_MISSION)

                dt = 0.05
                min_clr = 99.0
                shield_hits = 0
                reached_hold = False
                for _ in range(500):  # up to 25 s
                    t = round(t + dt, 4)
                    h = max(0.2, -float(pos[2]))
                    ranges, a0, da = _raycast_room_scan(pos[:2], yaw, boxes=boxes, room_half=room_half)
                    bins = obs_filt.update(obx.merge(obx.lidar_bins(ranges, a0, da, roll, pitch, h), None), yaw, t)

                    ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
                    ex.update_local_position(t, pos[0], pos[1], pos[2], vel[0], vel[1], vel[2], yaw,
                                             dist_bottom=h, dist_bottom_valid=True)
                    ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
                    ex.update_battery(t, 16.0, 0.80, cell_count=4, connected=True)
                    onode.ingest_vio_json(ex, {
                        "t": t, "source": "lidar", "q": 100, "lag_ms": 15.0,
                        "att_deg": [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)],
                    }, t)
                    ex.update_obstacles(t, bins)
                    st = ex.step(t)

                    if st["mission"]["phase"] == "rl_shield":
                        shield_hits += 1
                    if ex.state == oe.STATE_HOLDING and ctl.goals.done:
                        reached_hold = True
                        break
                    self.assertEqual(ex.state, oe.STATE_ACTIVE_MISSION,
                                     "%s unexpectedly left ACTIVE_MISSION -> %s (%s)" % (name, ex.state, ex.last_reason))
                    sp = ex.transport.setpoints[-1]
                    v_cmd = np.array(sp["vel_ned"], dtype=np.float64)
                    self.assertTrue(np.all(np.isfinite(v_cmd)))
                    self.assertLessEqual(float(np.linalg.norm(v_cmd[:2])), cfg.max_xy_vel_ms + 1e-6)
                    acc = (v_cmd - vel) / 0.25
                    vel = vel + (v_cmd - vel) * (dt / 0.25)
                    pos = pos + vel * dt
                    pitch = max(-0.25, min(0.25, -acc[0] / 9.81))
                    roll = max(-0.25, min(0.25, acc[1] / 9.81))
                    min_clr = min(min_clr, _min_clearance_to_room(pos[:2], boxes=boxes, room_half=room_half))

                self.assertTrue(reached_hold, "%s did not reach goal (final pos=%s, dist=%.2f m)"
                                % (name, pos[:2], math.hypot(pos[0] - 5.0, pos[1])))
                self.assertGreaterEqual(min_clr, 0.40,
                                        "%s collided with pillar (min_clr=%.3f m < 0.40 m)!" % (name, min_clr))
                self.assertLessEqual(math.hypot(pos[0] - 5.0, pos[1]), 0.35)
                _assert_no_arm_and_strict_json(self, ex, t)

    def test_dual_shield_unknown_sector_stop_and_close_wall_repulsion(self):
        """Defense-in-depth interaction between GeneralNavController SafetyShield and OffboardExecutive shield:
        (a) Unknown forward bin (65535): GeneralNavController treats as inf, OffboardExecutive shield stops it.
        (b) Close wall ahead (0.78 m < SafetyShield 0.92 m): SafetyShield repels backward (vn < 0),
            and OffboardExecutive shield ALLOWS the safe outward repulsion without deadlocking."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_airborne_exec(ex, t=10.0, pos=(0.0, 0.0, -1.05), yaw=0.0, h=1.05)
        ctl = rp.GeneralNavController(POLICY_RUN_V2, [(5.0, 0.0)], vmax=0.85, target_h=1.05, use_shield=True)
        ok, msg = ex.start_mission(10.0, ctl)
        self.assertTrue(ok, msg)
        t = _enter_offboard(ex, 10.0, pos=(0.0, 0.0, -1.05), yaw=0.0, h=1.05)

        # (a) Unknown forward sector (bin 0, 1, 71 = 65535)
        b_unk = np.full(oe.OBS_NB, 801, dtype=np.uint16)
        b_unk[0] = oe.OBS_UNKNOWN
        b_unk[1] = oe.OBS_UNKNOWN
        b_unk[71] = oe.OBS_UNKNOWN
        t = round(t + 0.05, 4)
        ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
        ex.update_local_position(t, 0.0, 0.0, -1.05, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.05, dist_bottom_valid=True)
        ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
        ex.update_battery(t, 16.0, 0.80, cell_count=4, connected=True)
        ex.update_vio(t, quality=100, lag_ms=15.0, source="lidar")
        ex.update_obstacles(t, b_unk)
        ex.step(t)
        sp_unk = ex.transport.setpoints[-1]
        self.assertAlmostEqual(sp_unk["vel_ned"][0], 0.0, places=5,
                               msg="OffboardExecutive shield failed to stop RL velocity into unknown sector!")
        self.assertAlmostEqual(sp_unk["vel_ned"][1], 0.0, places=5)

        # (b) Close wall ahead at 0.78 m -> SafetyShield repels backward (vn < -0.05 m/s) -> allowed!
        b_wall = np.full(oe.OBS_NB, 801, dtype=np.uint16)
        for k in (70, 71, 0, 1, 2):
            b_wall[k] = 78  # 0.78 m < SafetyShield hard_standoff (0.92 m)
        t = round(t + 0.05, 4)
        ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
        ex.update_local_position(t, 0.0, 0.0, -1.05, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.05, dist_bottom_valid=True)
        ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
        ex.update_battery(t, 16.0, 0.80, cell_count=4, connected=True)
        ex.update_vio(t, quality=100, lag_ms=15.0, source="lidar")
        ex.update_obstacles(t, b_wall)
        ex.step(t)
        sp_rep = ex.transport.setpoints[-1]
        self.assertLess(sp_rep["vel_ned"][0], -0.05,
                        "SafetyShield outward repulsion was deadlocked by OffboardExecutive shield (vn=%.3f)!"
                        % sp_rep["vel_ned"][0])

    def test_general_nav_low_bat_seamless_handoff_to_real_rth_and_notag_land(self):
        """GeneralNavController (run_v2) flies outbound -> low battery triggers seamless handoff
        to real rth.Return.step_exec(obs) -> retraces breadcrumbs home -> Tier-3 no-tag AUTO_LAND."""
        cfg = oe.ExecConfig(dry_run=False, low_bat_rth_v_cell=3.60, bat_debounce_s=1.0, bat_ema_tau_s=0.2)
        ex = oe.OffboardExecutive(cfg, transport=oe.MockTransport())
        pos = np.array([0.0, 0.0, -1.05], dtype=np.float64)
        vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        yaw = 0.0
        clear = np.full(oe.OBS_NB, 801, dtype=np.uint16)
        _seed_airborne_exec(ex, t=10.0, pos=tuple(pos), yaw=yaw, h=1.05, bins=clear)

        ctl = rp.GeneralNavController(POLICY_RUN_V2, [(8.0, 0.0)], vmax=0.85, target_h=1.05, use_shield=True)
        ok, msg = ex.start_mission(10.0, ctl)
        self.assertTrue(ok, msg)
        t = _enter_offboard(ex, 10.0, pos=tuple(pos), yaw=yaw, h=1.05, bins=clear)

        nav = oe.NAV_OFFBOARD
        rth_started = False
        dt = 0.05
        for _ in range(900):
            t = round(t + dt, 4)
            h = max(0.1, -float(pos[2]))
            v_bat = 14.1 if pos[0] >= 2.5 else 16.0
            ex.update_status(t, oe.ARMING_STATE_ARMED, nav)
            ex.update_land_detected(t, landed=(pos[2] >= -0.196 and nav == oe.NAV_AUTO_LAND))
            ex.update_local_position(t, pos[0], pos[1], pos[2], vel[0], vel[1], vel[2], yaw,
                                     dist_bottom=h, dist_bottom_valid=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
            ex.update_battery(t, v_bat, 0.15 if v_bat < 15 else 0.80, cell_count=4, connected=True)
            ex.update_vio(t, quality=100, lag_ms=15.0, source="lidar")
            ex.update_obstacles(t, clear)
            ex.update_rth_perception(mapped=None, pad_fix=None, overhead_clear=False, t=t)
            n_cmd = len(ex.transport.commands)
            ex.step(t)

            if ex.state == oe.STATE_ACTIVE_RTH and not rth_started:
                rth_started = True
                self.assertIsInstance(ex.rth_ctrl, rth.Return)
                self.assertGreaterEqual(len(ex.rth_ctrl._rel_crumbs), 3)
            if len(ex.transport.commands) > n_cmd:
                c = ex.transport.commands[-1]
                if c["command"] == oe.CMD_DO_SET_MODE and c["params"][:3] == (1.0, 4.0, 6.0):
                    nav = oe.NAV_AUTO_LAND
            if nav == oe.NAV_AUTO_LAND:
                pos[2] = min(-0.196, pos[2] + 0.30 * dt)
            elif ex.transport.setpoints and ex.transport.setpoints[-1]["t"] == t:
                sp = ex.transport.setpoints[-1]
                v_des = np.array(sp["vel_ned"], dtype=np.float64)
                vel = vel + (v_des - vel) * (dt / 0.25)
                pos = pos + vel * dt
                if sp["yawspeed"] is not None:
                    yaw = oe.wrap_pi(yaw + float(sp["yawspeed"]) * dt)
            if ex.state == oe.STATE_IDLE and rth_started:
                break

        self.assertTrue(rth_started, "GeneralNavController mission never handed off to RTH on low battery!")
        self.assertEqual(ex.state, oe.STATE_IDLE,
                         "RTH from GeneralNavController did not complete to IDLE (%s: %s)" % (ex.state, ex.last_reason))
        self.assertEqual(ex.status(t)["rth"]["landing_tier"], "ekf_clear")
        self.assertLessEqual(math.hypot(pos[0], pos[1]), 0.30)
        _assert_no_arm_and_strict_json(self, ex, t)


# ==============================================================================
# 4. Live Loopback HTTP IPC (127.0.0.1) & LegacyRthAdapter Parity
# ==============================================================================

class TestHttpIpcAndAdapterParity(unittest.TestCase):
    """Contract #8 HTTP IPC server (127.0.0.1) + bench_ctl.proxy_offboard + LegacyRthAdapter parity."""

    def test_live_loopback_http_ipc_all_endpoints_and_error_guards(self):
        """Exercise every Contract #8 HTTP endpoint over live loopback TCP with strict RFC JSON."""
        sim_t = [10.0]
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, geofence_radius_m=15.0), transport=oe.MockTransport())
        _seed_airborne_exec(ex, t=sim_t[0], pos=(1.0, 0.0, -1.05), h=1.05)
        bridge = onode.CommandBridge(ex, lambda: sim_t[0])
        srv = onode.start_ipc_server(bridge, host="127.0.0.1", port=0)
        url = "http://127.0.0.1:%d" % srv.server_port
        try:
            # GET /status -> strict JSON + all Contract #8 top-level keys
            with urllib.request.urlopen(url + "/status", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                st = _strict_json_loads(resp.read().decode("utf-8"))
            for key in ("t", "sim_t", "dry_run", "state", "active_mode", "last_reason", "cmd_seq",
                        "breadcrumbs_n", "ready", "home", "safety", "mission", "rth", "events", "staged_mission_id"):
                self.assertIn(key, st, "Missing Contract #8 /status key: %s" % key)

            # POST /home/set via bench_ctl.proxy_offboard
            code, obj = bench_ctl.proxy_offboard("/home/set", {"n": 0.0, "e": 0.0, "d": 0.0, "yaw": 0.0}, base_url=url)
            self.assertEqual(code, 200)
            self.assertTrue(obj["ok"])

            # POST /mission/upload (invalid -> 400; valid -> 200)
            code, obj = bench_ctl.proxy_offboard("/mission/upload", {"mission": {"tasks": []}}, base_url=url)
            self.assertEqual(code, 400)
            narrow_m = {
                "id": "ipc_m1", "name": "IPC test",
                "geofence": {"radius_m": 6.0, "min_agl_m": 0.4, "max_agl_m": 2.2},
                "tasks": [{"type": "goto", "frame": "home", "n": 4.0, "e": 0.0, "agl": 1.05}],
            }
            code, obj = bench_ctl.proxy_offboard("/mission/upload", {"mission": narrow_m}, base_url=url)
            self.assertEqual(code, 200)
            self.assertEqual(obj["mission_id"], "ipc_m1")

            # POST /mission/start -> ENTERING -> complete handshake -> ACTIVE_MISSION
            code, obj = bench_ctl.proxy_offboard("/mission/start", {}, base_url=url)
            self.assertEqual(code, 200)
            self.assertEqual(obj["state"], oe.STATE_ENTERING)
            self.assertAlmostEqual(ex.cfg.geofence_radius_m, 6.0, places=3)
            sim_t[0] = _enter_offboard(ex, sim_t[0], pos=(1.0, 0.0, -1.05), h=1.05)

            # POST /mission/pause -> HOLDING -> POST /mission/resume -> ACTIVE_MISSION
            code, obj = bench_ctl.proxy_offboard("/mission/pause", {}, base_url=url)
            self.assertEqual(code, 200)
            self.assertEqual(obj["state"], oe.STATE_HOLDING)
            code, obj = bench_ctl.proxy_offboard("/mission/resume", {}, base_url=url)
            self.assertEqual(code, 200)
            self.assertEqual(obj["state"], oe.STATE_ACTIVE_MISSION)

            # POST /rth/start with invalid height -> 400; valid -> 200 seamless ACTIVE_RTH
            code, obj = bench_ctl.proxy_offboard("/rth/start", {"height_m": "bad"}, base_url=url)
            self.assertEqual(code, 400)
            code, obj = bench_ctl.proxy_offboard("/rth/start", {"height_m": 1.05, "use_breadcrumbs": True}, base_url=url)
            self.assertEqual(code, 200)
            self.assertEqual(obj["state"], oe.STATE_ACTIVE_RTH)

            # POST /rth/cancel -> 200 CANCELLED
            code, obj = bench_ctl.proxy_offboard("/rth/cancel", {}, base_url=url)
            self.assertEqual(code, 200)
            self.assertEqual(obj["state"], oe.STATE_CANCELLED)

            # Malformed non-dict JSON body [] -> 400; unknown endpoint -> 404
            req_arr = urllib.request.Request(
                url + "/rth/start", data=b"[1,2,3]",
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_arr, timeout=3.0)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()

            code, obj = bench_ctl.proxy_offboard("/no/such/path", {}, base_url=url)
            self.assertEqual(code, 404)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_real_rth_step_exec_vs_legacy_rth_adapter_parity(self):
        """Real rth.Return.step_exec(obs) and LegacyRthAdapter (step-only proxy) produce matching
        Contract #8 outputs and identical velocity commands through transit -> Tier-3 land."""
        class _StepOnlyProxy(object):
            """Exposes ONLY legacy Return.step(...) (no step_exec) to exercise LegacyRthAdapter fallback."""
            def __init__(self, inner):
                self._inner = inner
            def step(self, *args, **kwargs):
                return self._inner.step(*args, **kwargs)
            @property
            def phase(self):
                return self._inner.phase
            @property
            def reason(self):
                return self._inner.reason
            @property
            def fallback(self):
                return self._inner.fallback
            @property
            def events(self):
                return self._inner.events
            @property
            def _landing_tier(self):
                return self._inner._landing_tier

        home = oe.make_home_record(n=0.0, e=0.0, d=0.0, yaw=0.0, valid=True, source="arming")
        direct = rth.Return(0.0, height=1.05)
        legacy_inner = rth.Return(0.0, height=1.05)
        adapted = oe.LegacyRthAdapter(_StepOnlyProxy(legacy_inner))
        clear = np.full(oe.OBS_NB, 801, dtype=np.uint16)

        req_keys = ("mode", "vn", "ve", "vd", "yaw_rate", "pn", "pe", "pd", "yaw",
                    "phase", "reason", "fallback", "request_land", "request_hold",
                    "request_rth", "done", "events", "meta")

        pos = np.array([1.2, 0.0, -1.05], dtype=np.float64)
        yaw = math.pi
        t = 0.0
        for _ in range(500):  # 25 s: since 6a95e1c the turn to the landing heading waits for 'align' (lands at 21.2 s)
            t = round(t + 0.05, 4)
            obs = {
                "t": t, "dt": 0.05, "pos_ned": tuple(pos), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": yaw, "h": -float(pos[2]), "h_valid": True,
                "bins": clear, "bins_fresh": True, "home": home,
                "mapped": None, "fix": None, "fresh": True,
                "pilot_override": False, "overhead_clear": False,
            }
            a_dir = direct.step_exec(obs)
            a_leg = adapted.step_exec(obs)
            for k in req_keys:
                self.assertIn(k, a_dir)
                self.assertIn(k, a_leg)
            self.assertEqual(a_dir["mode"], a_leg["mode"])
            self.assertEqual(a_dir["phase"], a_leg["phase"])
            self.assertEqual(a_dir["request_land"], a_leg["request_land"])
            self.assertEqual(a_dir["done"], a_leg["done"])
            self.assertEqual(a_dir["events"], a_leg["events"])
            self.assertEqual(a_dir["meta"].get("landing_tier"), a_leg["meta"].get("landing_tier"))
            for f in ("vn", "ve", "vd", "yaw_rate"):
                self.assertAlmostEqual(a_dir[f], a_leg[f], places=7)
            if a_dir["request_land"]:
                break
            pos = pos + np.array([a_dir["vn"], a_dir["ve"], a_dir["vd"]], dtype=np.float64) * 0.05
            yaw = oe.wrap_pi(yaw + a_dir["yaw_rate"] * 0.05)
        self.assertEqual(direct.phase, "land")
        self.assertEqual(legacy_inner.phase, "land")


# ==============================================================================
# 5. Wave-4 SOTA Planning (EGO B-Spline, CBF-QP, FASTER Yaw & ORCA Bystanders)
# ==============================================================================

class TestWave4SotaPlanningCbfOrca(unittest.TestCase):
    """End-to-end verification of promoted Wave-4 SOTA planning & safety in mission_nav.py."""

    def test_qp_2d_exactness_feasible_infeasible_and_degenerate(self):
        """solve_2d_halfplane_qp solves feasible & pinched 2D QPs accurately and handles NaN/Inf."""
        # Single wall ahead: vn <= 0.2 -> normal (-1, 0), c = -0.2
        l1 = mn.make_halfplane(-1.0, 0.0, -0.2)
        vx, vy, feas = mn.solve_2d_halfplane_qp(0.8, 0.5, [l1], vmax=0.85)
        self.assertTrue(feas)
        self.assertAlmostEqual(vx, 0.2, places=6)
        self.assertAlmostEqual(vy, 0.5, places=6)  # 100% tangential velocity preserved!

        # Pinched opposing walls (infeasible: vn >= 0.4 AND vn <= -0.4) -> minimax midpoint vn = 0.0
        la = mn.make_halfplane(1.0, 0.0, 0.4)
        lb = mn.make_halfplane(-1.0, 0.0, 0.4)
        vx2, vy2, feas2 = mn.solve_2d_halfplane_qp(0.7, 0.3, [la, lb], vmax=0.85, num_fixed_lines=0)
        self.assertFalse(feas2)
        self.assertAlmostEqual(vx2, 0.0, places=5)
        self.assertLessEqual(math.hypot(vx2, vy2), 0.85 + 1e-6)

        # NaN / Inf / negative vmax -> finite zero velocity
        for bad_v in ((float("nan"), 0.5, 0.85), (0.5, float("inf"), 0.85), (0.5, 0.5, -1.0), (0.5, 0.5, 0.0)):
            rx, ry, _ = mn.solve_2d_halfplane_qp(bad_v[0], bad_v[1], [l1], vmax=bad_v[2])
            self.assertTrue(math.isfinite(rx) and math.isfinite(ry))
            self.assertEqual((rx, ry), (0.0, 0.0))

    def test_ego_bspline_cbf_beats_legacy_flight_time_with_high_clearance(self):
        """Promoted MissionNav (EGO B-spline + CBF-QP + FASTER yaw + ORCA) passes all 4 core
        cluttered/table/RTH scenarios with 0 contacts, >= 0.55 m clearance, and >= 25% faster time."""
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        for _p in (os.path.join(repo, "scripts"), os.path.join(repo, "real", "laptop")):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        import rl_px4_sitl_bench as rlb
        import rd_sota_planning_cbf as rd
        sota_times, leg_times = [], []
        for sn in ("cluttered_room", "u_trap_detour", "low_table_slalom", "rth_cluttered_return"):
            sc = rlb.get_scenario(sn)
            # Default promoted MissionNav
            r_sota = rlb.run_offline_episode({"name": "mission_astar", "kind": "mission_astar", "vmax": 0.85}, sc, seed=0)
            self.assertTrue(r_sota["passed"], "Promoted MissionNav failed %s: %s" % (sn, r_sota))
            self.assertEqual(r_sota["contacts"], 0)
            self.assertGreaterEqual(r_sota["min_clearance_m"], 0.55, "%s clr=%.3f" % (sn, r_sota["min_clearance_m"]))
            sota_times.append(r_sota["elapsed_s"])

            # Explicit legacy rollback flags
            m_dict = {
                "id": "leg_" + sn, "name": sc["description"], "frame": "home_ned",
                "defaults": {"speed_ms": 0.85, "accel_ms2": 0.90, "yaw_rate_deg_s": 20.0,
                             "accept_radius_m": 0.30, "timeout_s": float(sc["timeout_s"]), "abort_policy": "hold"},
                "geofence": {"radius_m": float(sc["geofence_r"]), "min_agl_m": 0.30, "max_agl_m": 2.5},
                "tasks": [{"type": "goto", "n": float(g[0]), "e": float(g[1]), "agl": rlb.TARGET_H} for g in sc["goals_ned"]],
            }
            leg_cfg = mn.PlannerConfig(use_ego_bspline=False, use_cbf_guard=False,
                                       use_fast_yaw=False, use_dynamic_orca=False)
            # Run legacy rollback directly through OffboardExecutive
            r_leg = rd.run_offline_episode_custom("leg", lambda s, _m=m_dict, _c=leg_cfg: mn.MissionNav(_m, planner_cfg=_c), sc, seed=0)
            self.assertTrue(r_leg["passed"], "Legacy rollback failed %s: %s" % (sn, r_leg))
            leg_times.append(r_leg["elapsed_s"])

        speedup = 1.0 - (sum(sota_times) / max(sum(leg_times), 1e-6))
        self.assertGreaterEqual(speedup, 0.25, "Expected >= 25%% speedup, got %.1f%% (%s vs %s)" % (
            100.0 * speedup, sota_times, leg_times))

    def test_orca_moving_bystanders_pure_lidar_tracker_zero_collisions(self):
        """Production MissionNav (pure 10 Hz LidarBystanderTracker, NO oracle dynamic_obs!) clears
        all 4 non-cooperative 1.2 m/s walking-bystander scenarios with 0 collisions & >= 0.25 m clr."""
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        for _p in (os.path.join(repo, "scripts"), os.path.join(repo, "real", "laptop")):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        import rd_sota_planning_cbf as rd
        for sc in rd.get_dynamic_scenarios():
            def _fac(s):
                nav = mn.MissionNav(rd._make_mission_dict(s, 0.85))
                _orig = nav.step_exec
                def _strip_oracle(obs, __o=_orig):
                    if "dynamic_obs" in obs:
                        obs = dict(obs)
                        obs.pop("dynamic_obs", None)
                    return __o(obs)
                nav.step_exec = _strip_oracle
                return nav

            res = rd.run_dynamic_episode("prod_lidar_orca", _fac, sc, seed=0)
            self.assertTrue(res["passed"], "Dynamic scenario %s failed: %s" % (sc["name"], res))
            self.assertEqual(res["contacts"], 0, "Collision on %s: %s" % (sc["name"], res))
            self.assertGreaterEqual(res["min_clearance_m"], 0.25,
                                    "Low clearance on %s: %.3f m" % (sc["name"], res["min_clearance_m"]))

    def test_orca_pilot_takeover_zero_tick_and_backward_clock_jump(self):
        """Pilot override cancels in 0.000 s mid-ORCA maneuver, and -500 s clock jump rebases cleanly."""
        m_norm = mn.load_mission({
            "id": "orca_safety", "name": "ORCA Safety", "frame": "home_ned",
            "defaults": {"speed_ms": 0.85, "abort_policy": "hold", "timeout_s": 60.0},
            "tasks": [{"type": "goto", "n": 6.0, "e": 0.0, "agl": 1.05}],
        })
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_airborne_exec(ex, t=500.0, pos=(0.0, 0.0, -1.05), h=1.05)
        nav = mn.MissionNav(m_norm)
        ok, msg = ex.start_mission(500.0, nav)
        self.assertTrue(ok, msg)
        t = _enter_offboard(ex, 500.0, pos=(0.0, 0.0, -1.05), h=1.05)

        # Feed a moving bystander approaching head-on via raw 72-bin lidar scans (10 Hz)
        for k in range(10):
            t = round(t + 0.05, 4)
            bx = 3.5 - 1.2 * (k * 0.05)
            bins = np.full(oe.OBS_NB, 600, dtype=np.uint16)
            bins[0] = int(round((bx - 0.30) * 100.0))
            bins[1] = int(round((bx - 0.28) * 100.0))
            bins[71] = int(round((bx - 0.28) * 100.0))
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
            ex.update_local_position(t, 0.0, 0.0, -1.05, 0.5, 0.0, 0.0, 0.0,
                                     True, True, True, True, 1.05, True)
            ex.update_obstacles(t, bins)
            ex.step(t)

        # Inject -450 s backward clock jump into MissionNav directly -> must remain finite & non-stalled
        t_jump = 60.0
        act_j = nav.step_exec({
            "t": t_jump, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.4, 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "bins": np.full(oe.OBS_NB, 600, dtype=np.uint16),
            "bins_fresh": True, "home": ex.home, "fresh": True, "pilot_override": False,
        })
        self.assertTrue(all(math.isfinite(act_j[k]) for k in ("vn", "ve", "vd", "yaw_rate")))

        # Pilot stick override -> exact 0.000 s cancel, zero extra setpoints
        sp_before = len(ex.transport.setpoints)
        t_ov = round(t + 0.05, 4)
        ex.update_status(t_ov, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
        ex.update_rc(t_ov, 0.30, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6)
        st_ov = ex.step(t_ov)
        self.assertEqual(ex.state, oe.STATE_CANCELLED)
        self.assertTrue(st_ov["safety"]["pilot_override"])
        self.assertEqual(len(ex.transport.setpoints), sp_before)

    def test_orca_bounded_deadlock_pause_prevents_infinite_stall(self):
        """Even under continuous phantom dynamic_obs, _orca_pause_s caps at 8.0 s so deadlock still fires."""
        nav = mn.MissionNav(
            {"id": "dl_orca", "name": "dl_orca", "tasks": [
                {"type": "goto", "n": 5.0, "e": 0.0, "agl": 1.05, "abort_policy": "hold", "timeout_s": 60.0}
            ]},
            planner_cfg=mn.PlannerConfig(deadlock_window_s=3.0, patience_s=4.0),
        )
        home = oe.make_home_record(valid=True)
        # Close obstacle blocking forward motion + continuous phantom dynamic_obs at (1.3, 0)
        bins = np.full(oe.OBS_NB, 500, dtype=np.uint16)
        for k in (69, 70, 71, 0, 1, 2, 3):
            bins[k] = 95
        aborted = False
        for i in range(300):  # 15 s (> 8.0 s ORCA pause cap + 3.0 s deadlock window)
            act = nav.step_exec({
                "t": i * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 1.05, "bins": bins, "bins_fresh": True, "home": home, "fresh": True,
                "dynamic_obs": [{"id": 99, "pn": 1.4, "pe": 0.0, "vn": -0.6, "ve": 0.0, "r": 0.30}],
            })
            if act.get("request_hold") and "deadlock" in act.get("reason", ""):
                aborted = True
                break
        self.assertTrue(aborted, "Continuous dynamic_obs defeated deadlock detector beyond 8.0 s cap!")

    def test_rth_180deg_branch_cut_retrace_detour_no_yaw_chatter(self):
        """Regression for rth.py:1105-1230 +-180 deg branch-cut yaw flip-flop (retrace <-> detour).

        When RTH starts facing ~180 deg opposite the last breadcrumb right on a 5-deg lidar bin
        boundary of an off-axis pillar, discrete bin jitter must NOT trap rth.Return in a 20 Hz
        +0.244 / -0.244 rad/s limit cycle until stagnation hold.
        """
        boxes = [(2.3, 3.1, 0.6, 1.4)]
        crumbs = [
            (0.0, 0.0), (0.44, -0.13), (0.88, -0.26), (1.31, -0.40), (1.75, -0.53),
            (2.19, -0.64), (2.66, -0.68), (3.11, -0.65), (3.56, -0.54), (3.99, -0.42),
            (4.43, -0.30), (4.87, -0.18), (5.31, -0.05),
        ]
        home = oe.make_home_record(n=0.0, e=0.0, d=0.0, yaw=0.0, valid=True, source="arming")
        ctrl = rth.Return(0.0, height=1.05, breadcrumbs=crumbs)

        pos = np.array([5.70, 0.05, -1.05], dtype=np.float64)
        vel = np.zeros(3, dtype=np.float64)
        yaw = math.radians(15.61)
        dt = 0.05
        yaw_sign_flips = 0
        prev_yr = 0.0
        reached_home = False

        for k in range(700):  # up to 35 s
            t = 23.2 + k * dt
            ranges, a0, da = _raycast_room_scan((pos[0], pos[1]), yaw, boxes=boxes, room_half=9.0)
            bins = obx.merge(obx.lidar_bins(ranges, a0, da, 0.0, 0.0, 1.05), None)
            act = ctrl.step_exec({
                "t": t, "dt": dt, "pos_ned": tuple(pos), "vel_ned": tuple(vel),
                "yaw": yaw, "h": -float(pos[2]), "h_valid": True,
                "bins": bins, "bins_fresh": True, "home": home,
                "mapped": (-float(pos[0]), -float(pos[1])), "fix": None,
                "fresh": True, "pilot_override": False, "overhead_clear": False,
            })
            yr = float(act["yaw_rate"])
            if prev_yr * yr < -0.02:
                yaw_sign_flips += 1
            prev_yr = yr
            self.assertFalse(act["request_hold"],
                             "rth.Return stalled/held at k=%d (phase=%s, reason=%s, yaw=%.1f deg)"
                             % (k, act["phase"], act["reason"], math.degrees(yaw)))
            if act["request_land"] or math.hypot(pos[0], pos[1]) < 0.30:
                reached_home = True
                break
            v_des = np.array([act["vn"], act["ve"], act["vd"]], dtype=np.float64)
            vel = vel + (v_des - vel) * (dt / 0.25)
            pos = pos + vel * dt
            yaw = oe.wrap_pi(yaw + yr * dt)

        self.assertTrue(reached_home, "rth.Return failed to turn around & reach home (end pos=%s)" % (pos,))
        self.assertLessEqual(yaw_sign_flips, 6, "Excessive yaw-rate sign reversals: %d" % yaw_sign_flips)

    def test_wave4_phase_c_cbf_qp_corridor_no_fling_and_guards(self):
        """Regression for MC-W4-BUG-1/3 and RT3-01a/02a/03a/03b in mission_nav.py & rth.py."""
        import warnings

        # RT3-01a: Narrow infeasible corridor (< 2*hard_standoff) must NOT fling hover at full vmax
        hps = [mn.make_halfplane(1.0, 0.0, 0.1), mn.make_halfplane(-1.0, 0.0, 0.1)]
        vx, vy, feas = mn.solve_2d_halfplane_qp(0.0, 0.0, hps, 2.0)
        self.assertFalse(feas)
        self.assertLessEqual(math.hypot(vx, vy), 1e-4)

        cbf = mn.CbfQpSafetyFilter()
        for (b_r, b_l), (d_r, d_l) in (
            ((18, 54), (70, 70)),
            ((18, 54), (85, 85)),
            ((18, 54), (40, 90)),
            ((17, 55), (70, 70)),
            ((19, 53), (70, 70)),
            ((17, 55), (40, 90)),
        ):
            bins_h = [800] * oe.OBS_NB
            bins_h[b_r] = d_r
            bins_h[b_l] = d_l
            v_out, _, _, _ = cbf.filter_vel_ned((0.0, 0.0, 0.0), 0.0, bins_h, 2.0)
            self.assertLessEqual(
                math.hypot(float(v_out[0]), float(v_out[1])), 0.30,
                "Narrow corridor bins[%d,%d]=(%d,%d) flung hover to %r" % (b_r, b_l, d_r, d_l, v_out),
            )

        # MC-W4-BUG-1a + 1b + RT3-02a: INF/huge extra_lines, yaw=NaN, and 0 cm all-contact fail closed
        v_inf, em_inf, _, _ = cbf.filter_vel_ned(
            [0.5, 0.0], 0.0, [400] * oe.OBS_NB, 1.0, extra_lines=[(0.0, float("inf"), 1.0, 0.0)]
        )
        self.assertTrue(np.all(np.isfinite(v_inf)) and em_inf)
        self.assertEqual((float(v_inf[0]), float(v_inf[1])), (0.0, 0.0))

        vx_h, vy_h, feas_h = mn.solve_2d_halfplane_qp(0.5, 0.0, [(1e160, 0.0, 0.0, 1.0)], 1.0)
        self.assertTrue(feas_h and math.isfinite(vx_h) and math.isfinite(vy_h))

        v_ny, em_ny, unk_ny, _ = cbf.filter_vel_ned([1.0, 0.0], float("nan"), [50] * oe.OBS_NB, 2.0)
        self.assertEqual((float(v_ny[0]), float(v_ny[1])), (0.0, 0.0))
        self.assertTrue(em_ny and unk_ny)

        v_z, em_z, _, act_z = cbf.filter_vel_ned([1.0, 0.0], 0.0, [0] * oe.OBS_NB, 2.0)
        self.assertLessEqual(math.hypot(float(v_z[0]), float(v_z[1])), 1e-4)
        self.assertTrue(em_z and act_z)

        # RT3-03a: EgoBsplineOptimizer handles NaN start without ValueError
        grid = mn.LocalOccupancyGrid(mn.PlannerConfig())
        res_ego = mn.EgoBsplineOptimizer().optimize((float("nan"), 0.0), [(1.0, 0.0), (2.0, 0.0)], grid)
        self.assertTrue(bool(np.all(np.isfinite(res_ego["pts"]))))

        # MC-W4-BUG-1c: NaN t, home.d=NaN in pos_vel_ned, and float NaN/Inf/neg bins with dyn_obs
        spec = {"id": "w4c", "frame": "home_ned", "tasks": [{"type": "goto", "n": 4.0, "e": 0.0, "agl": 1.05}]}
        obs_ok = {
            "t": 10.0, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "home": {"n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0, "valid": True},
            "bins": np.full(oe.OBS_NB, 400, dtype=np.uint16), "bins_fresh": True, "fresh": True,
            "pilot_override": False,
        }
        nav_t = mn.MissionNav(spec)
        act_nt = nav_t.step_exec(dict(obs_ok, t=float("nan")))
        self.assertTrue(act_nt["request_hold"])
        self.assertIsNone(nav_t._task_start_t)

        nav_pv = mn.MissionNav(spec, planner_cfg={"setpoint_mode": "pos_vel_ned"})
        obs_pv = dict(obs_ok, home={"n": 0.0, "e": 0.0, "d": float("nan"), "h_ground": 0.0, "valid": True})
        nav_pv.step_exec(obs_pv)
        act_pv = nav_pv.step_exec(dict(obs_pv, t=10.1))
        self.assertEqual(act_pv["mode"], "vel_ned")
        self.assertTrue(all(math.isfinite(act_pv[k]) for k in ("vn", "ve", "vd", "yaw_rate")))

        b_mix = np.full(oe.OBS_NB, 400.0, dtype=np.float64)
        b_mix[0] = 170.0
        b_mix[10] = float("nan")
        b_mix[11] = float("inf")
        b_mix[12] = -50.0
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always", RuntimeWarning)
            act_b = mn.MissionNav(spec).step_exec(dict(
                obs_ok, bins=b_mix,
                dynamic_obs=[{"id": 1, "pn": 2.0, "pe": 0.0, "vn": -0.8, "ve": 0.0, "r": 0.3}],
            ))
        self.assertEqual(len(wrec), 0)
        self.assertTrue(all(math.isfinite(act_b[k]) for k in ("vn", "ve", "vd", "yaw_rate")))

        # MC-W4-BUG-3 + RT3-03b: rth near_home_creep holds yaw without a locked pad (6a95e1c) & finite yaw_cmd guard
        ret = rth.Return(math.pi, height=1.05)
        self.assertEqual(ret._yaw_cmd_with_hysteresis(float("nan"), 0.6), 0.0)
        self.assertEqual(ret._yaw_cmd_with_hysteresis(0.5, float("nan")), 0.0)
        ret.phase = "return"
        raw_clear = np.full(oe.OBS_NB, 400, dtype=np.uint16)
        yrs = [float(ret.step(200.0 + 0.05 * k, np.array([0.55, 0.0]),
                              0.02 if k % 2 == 0 else -0.02, 1.05, raw_clear)[3])
               for k in range(16)]
        self.assertEqual(yrs, [0.0] * 16)

    def test_wave5_low_table_slalom_far_splash_and_blocked_goal_yaw_carve(self):
        """Regression for Wave-4 live-3D SITL low_table_slalom failure (`blocked > 3.5 s`):
        (1) 2-frame far-range (>3.5 m) pitch-lag depth floor splashes do not poison occ>=occ_thresh,
            while 1-frame close (<2.5 m) and 3-frame far walls still latch immediately/reliably.
        (2) When phantom occupied cells block the goal from off-axis (+25 deg vs +68 deg goal),
            MissionNav actively yaws its forward +-35 deg D430 cone toward the goal, carves the
            stale hit, and completes the waypoint (while a real obstacle still aborts cleanly).
        (3) LidarBystanderTracker rejects 87-deg D430 edge-clipped clusters (bins 63-65 / 7-9)
            and slow static-pillar face creep (disp/age < 0.60*min_speed).
        """
        # 1. Close (<2.5 m) 1-frame latch & far (4.4 m) 2-frame latch + blind-zone (<1.65 m) anti-carving
        grid = mn.LocalOccupancyGrid(mn.PlannerConfig(), origin_ne=(0.0, 0.0))
        b_far = np.full(oe.OBS_NB, 800, dtype=np.uint16)
        b_far[0] = 440  # 4.4 m far hit ahead
        grid.update_from_bins((0.0, 0.0), 0.0, b_far)
        ci_f, cj_f = grid.world_to_cell(4.4, 0.0)
        self.assertLess(float(grid.occ[ci_f, cj_f]), float(grid.cfg.occ_thresh),
                        "1-frame 4.4 m hit latched prematurely!")
        grid.update_from_bins((0.0, 0.0), 0.0, b_far)
        self.assertGreaterEqual(float(grid.occ[ci_f, cj_f]), float(grid.cfg.occ_thresh),
                                "2-frame 4.4 m low-table/wall hit failed to latch!")
        b_close = np.full(oe.OBS_NB, 800, dtype=np.uint16)
        b_close[0] = 180  # 1.8 m close table
        grid.update_from_bins((0.0, 0.0), 0.0, b_close)
        ci_c, cj_c = grid.world_to_cell(1.8, 0.0)
        self.assertGreaterEqual(float(grid.occ[ci_c, cj_c]), float(grid.cfg.occ_thresh),
                                "1-frame close 1.8 m low table failed to latch!")
        # 1b. Close (<1.65 m) D430 blind-zone clear rays MUST NOT carve an existing low-table cell
        ci_bz, cj_bz = grid.world_to_cell(1.10, 0.0)
        grid.occ[ci_bz, cj_bz] = np.float32(2.0)
        b_clear6 = np.full(oe.OBS_NB, 600, dtype=np.uint16)
        for _ in range(10):
            grid.update_from_bins((0.0, 0.0), 0.0, b_clear6)
        self.assertGreaterEqual(float(grid.occ[ci_bz, cj_bz]), float(grid.cfg.occ_thresh),
                                "Blind-zone (<1.65 m) clear D430 ray carved a 0.65 m low table!")
        self.assertLess(float(grid.occ[ci_f, cj_f]), float(grid.cfg.occ_thresh),
                        "Outside-blind-zone (4.4 m) clear D430 ray failed to carve phantom hit!")

        # 2. Exact live-SITL low_table_slalom blocked-goal recovery via active D430 inspection yaw
        spec = {
            "id": "lts_carve", "frame": "home_ned",
            "defaults": {"speed_ms": 0.85, "yaw_rate_deg_s": 20.0, "accept_radius_m": 0.30,
                         "timeout_s": 40.0, "abort_policy": "hold"},
            "tasks": [{"type": "goto", "n": 7.0, "e": 0.0, "agl": 1.05}],
        }
        home = {"n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.196, "valid": True}
        clear_bins = np.full(oe.OBS_NB, 600, dtype=np.uint16)
        # without the smaller margins (2026-12-23), which would pass the phantom before it blocks anything
        nav = mn.MissionNav(spec, planner_cfg={"squeeze_margins_m": (), "wp_near_wall_m": 0.0})
        # Initialize grid at live-SITL failure pose (5.34, -3.04), yaw=+25 deg (goal at +68 deg!)
        pos = np.array([5.34, -3.04], dtype=np.float64)
        yaw = math.radians(25.0)
        nav.step_exec({
            "t": 10.0, "dt": 0.05, "pos_ned": (pos[0], pos[1], -0.854), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": yaw, "h": 1.05, "home": home, "bins": clear_bins, "bins_fresh": True, "fresh": True,
        })
        # Inject the exact two phantom cells from live Gazebo SITL ((6.80, 0.65) and (6.80, 0.80), occ=2.0)
        for pn_p, pe_p in ((6.80, 0.65), (6.80, 0.80)):
            ci_p, cj_p = nav.grid.world_to_cell(pn_p, pe_p)
            nav.grid.occ[ci_p, cj_p] = np.float32(2.0)
        nav.grid._dirty = True
        nav.grid._dirty_carve = True
        nav._detour_path = []
        nav._detour_active = False

        saw_blocked_yaw = False
        recovered = False
        vel = np.zeros(3, dtype=np.float64)
        for k in range(1, 300):
            t = 10.0 + k * 0.05
            act = nav.step_exec({
                "t": t, "dt": 0.05, "pos_ned": (pos[0], pos[1], -0.854), "vel_ned": tuple(vel),
                "yaw": yaw, "h": 1.05, "home": home, "bins": clear_bins, "bins_fresh": True, "fresh": True,
            })
            if act["phase"] == "blocked" and float(act["yaw_rate"]) > 0.05:
                saw_blocked_yaw = True
            if saw_blocked_yaw and act["phase"] in ("goto", "detour"):
                recovered = True
            self.assertFalse(act.get("request_hold"),
                             "Aborted on carvable phantom goal hit at t=%.2f (%s)" % (t, act.get("reason")))
            if act.get("done"):
                break
            v_des = np.array([act["vn"], act["ve"], act["vd"]], dtype=np.float64)
            vel = vel + (v_des - vel) * (0.05 / 0.22)
            pos = pos + vel[:2] * 0.05
            yaw = oe.wrap_pi(yaw + float(act["yaw_rate"]) * 0.05)
        self.assertTrue(saw_blocked_yaw, "Blocked state did not actively yaw D430 toward blocked goal!")
        self.assertTrue(recovered and nav.done, "Failed to carve phantom goal hit and reach (7.0, 0.0)!")

        # 2b. Verify a REAL persistent obstacle covering the goal STILL cleanly aborts after patience_s
        nav_real = mn.MissionNav(spec, planner_cfg={"patience_s": 2.0})
        pos_r = np.array([5.34, -3.04], dtype=np.float64)
        yaw_r = math.radians(25.0)
        nav_real.step_exec({
            "t": 10.0, "dt": 0.05, "pos_ned": (pos_r[0], pos_r[1], -0.854), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": yaw_r, "h": 1.05, "home": home, "bins": clear_bins, "bins_fresh": True, "fresh": True,
        })
        aborted_real = False
        for k in range(1, 100):
            t = 10.0 + k * 0.05
            # Keep solid wall directly on goal (7.0, 0.0) so D430 continuously confirms it
            ci_g, cj_g = nav_real.grid.world_to_cell(7.0, 0.0)
            nav_real.grid.occ[ci_g, cj_g] = np.float32(5.0)
            nav_real.grid._dirty = True
            nav_real.grid._dirty_carve = True
            act_r = nav_real.step_exec({
                "t": t, "dt": 0.05, "pos_ned": (pos_r[0], pos_r[1], -0.854), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": yaw_r, "h": 1.05, "home": home, "bins": np.full(oe.OBS_NB, 120, dtype=np.uint16),
                "bins_fresh": True, "fresh": True,
            })
            if act_r.get("request_hold") and "waypoint unreachable" in str(act_r.get("reason", "")):
                aborted_real = True
                break
            yaw_r = oe.wrap_pi(yaw_r + float(act_r["yaw_rate"]) * 0.05)
        self.assertTrue(aborted_real, "Real persistent blocked goal failed to trigger the patience_s abort!")

        # 3. LidarBystanderTracker: 87-deg D430 edge bins (63-65 / 7-9) and slow static-pillar creep -> 0 FPs
        bt = mn.LidarBystanderTracker()
        for k in range(8):
            b_edge = np.full(oe.OBS_NB, 800, dtype=np.uint16)
            b_edge[7] = 280
            b_edge[8] = 285
            dyn_e, _ = bt.update(1.0 + k * 0.1, (0.0, 0.0), math.radians(-k * 3.0), b_edge)
            self.assertEqual(dyn_e, [], "87-deg D430 edge cluster (bins 7-8) spawned false bystander!")

        # 4. plan_astar start-escape up to _hard_r_cells+1 (r=5 > old r=4 limit) without jumping walls
        g_esc = mn.LocalOccupancyGrid(mn.PlannerConfig(), origin_ne=(0.0, 0.0))
        ci_h, cj_h = g_esc.world_to_cell(0.0, 0.45)  # 0.45 m East -> inflated disk covers start to r=5
        g_esc.occ[ci_h, cj_h] = np.float32(3.2)
        g_esc._dirty = True
        p_esc = g_esc.plan_astar((0.0, 0.0), (4.0, 0.0))
        self.assertIsNotNone(p_esc, "plan_astar failed to escape r=5 inflated margin around 0.45 m hit!")
        # Solid wall spanning full width at n=0.30 m must NOT be jumped over by start-escape
        g_wall = mn.LocalOccupancyGrid(mn.PlannerConfig(), origin_ne=(0.0, 0.0))
        ci_w, _ = g_wall.world_to_cell(0.30, 0.0)
        g_wall.occ[ci_w, :] = np.float32(5.0)
        g_wall._dirty = True
        self.assertIsNone(g_wall.plan_astar((0.0, 0.0), (4.0, 0.0)),
                          "plan_astar start-escape jumped THROUGH a solid wall!")

        # RT4-01a: Sealed 1-cell 45-deg diagonal wall & sealed 1-cell diamond must NEVER be squeezed through
        g_diag = mn.LocalOccupancyGrid(mn.PlannerConfig(), origin_ne=(0.0, 0.0))
        r0, c0 = g_diag.world_to_cell(0.0, 0.0)
        for k in range(-40, 41):
            for off in (1, -5):
                rr, cc = r0 + k, c0 + off - k
                if 0 <= rr < g_diag.n_cells and 0 <= cc < g_diag.n_cells:
                    g_diag.occ[rr, cc] = np.float32(5.0)
        g_diag._dirty = True
        self.assertIsNone(g_diag.plan_astar((0.0, 0.0), (3.0, 3.0)),
                          "RT4-01a plan_astar squeezed diagonally through sealed 45-deg 1-cell wall!")
        g_box = mn.LocalOccupancyGrid(mn.PlannerConfig(), origin_ne=(0.0, 0.0))
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            g_box.occ[r0 + dr, c0 + dc] = np.float32(5.0)
        g_box._dirty = True
        self.assertIsNone(g_box.plan_astar((0.0, 0.0), (3.0, 3.0)),
                          "RT4-01a plan_astar jumped out of sealed 1-cell 4-connected box!")

        # RT4-01b: phase='blocked' yaw-carve with goal 180 deg behind + +-0.02 rad jitter has 0 sign flips
        nav_180 = mn.MissionNav({
            "id": "blk180", "frame": "home_ned",
            "defaults": {"blocked_timeout_s": 3.5, "abort_policy": "rth"},
            "tasks": [{"type": "goto", "n": -5.0, "e": 0.0, "agl": 1.05}],
        })
        yrs_blk = []
        for i in range(60):
            cmd_b = nav_180.step_exec({
                "t": 1.0 + i * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.02 if ((i // 5) % 2 == 0) else -0.02, "h": 1.05,
                "bins": [120] * oe.OBS_NB,
                "home": {"valid": True, "n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0},
            })
            if nav_180.phase == "blocked":
                yrs_blk.append(float(cmd_b["yaw_rate"]))
        self.assertGreaterEqual(len(yrs_blk), 40)
        self.assertEqual(sum(1 for a, b in zip(yrs_blk, yrs_blk[1:]) if a * b < -1e-4), 0)


if __name__ == "__main__":
    unittest.main()
