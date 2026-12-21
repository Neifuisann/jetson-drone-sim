#!/usr/bin/env python3
"""Offline verification suite for ActivePerceptionYaw (L1-L4), Dynamic C3BF, and FOV-edge tracker.

Covers:
  - L1: 24x15 deg world richness ring + optimal 180 deg / >= 115 deg branch-cut turn direction
  - L2: Predictive directional yaw-rate throttle (min(C, R_turn) < 30) & low-texture speed cap (< 22)
  - L3: Bounded +-20 deg Fisher-info yaw bias clamped strictly within +-35 deg D430 safe cone
  - L4: 0.00 deg blind yaw freeze on holdover/none/land (rth.py & mission_nav.py) + lidar_odom <= 0.55
  - Stale / None / NaN / negative / future-stamped .ir_texture.json fail-safe handling
  - LidarBystanderTracker +-40 deg FOV-edge detection vs yaw-clipped static low-table rejection
  - CbfQpSafetyFilter dynamic collision-cone C3BF retreat + off-center narrow-corridor midpoint yield
  - End-to-end ir_tex plumbing into Return.step_exec and MissionNav.step_exec

Run:
  python3 -m pytest real/laptop/test_active_perception.py -v
"""
import math
import os
import sys
import unittest

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
if JETSON_DIR not in sys.path:
    sys.path.insert(0, JETSON_DIR)

import mission_nav as mn  # noqa: E402
import nav_primitives as npv  # noqa: E402
import rth  # noqa: E402


class TestActivePerceptionYawLayers(unittest.TestCase):
    def test_l1_world_ring_and_large_turn_direction(self):
        """180 deg / >= 115 deg turns break CW/CCW branch cut toward richer side (live + world ring)."""
        ap = npv.ActivePerceptionYaw()
        # Live R >> L favors CW (+1)
        tex_r = {"t": 10.0, "tex": 35.0, "L": 8.0, "C": 25.0, "R": 62.0, "fast_n": 180.0, "grid_cov": 0.8, "clip": 0.01}
        self.assertEqual(ap.choose_turn_dir(0.0, math.pi, ir_tex=tex_r, now_t=10.0), 1)
        # Live L >> R favors CCW (-1)
        tex_l = {"t": 10.1, "tex": 35.0, "L": 64.0, "C": 25.0, "R": 7.0, "fast_n": 180.0, "grid_cov": 0.8, "clip": 0.01}
        self.assertEqual(ap.choose_turn_dir(0.0, -math.pi, ir_tex=tex_l, now_t=10.1), -1)

        # Populate world richness ring: East (+90 deg) rich (65), West (-90 deg) blank (6)
        ap_ring = npv.ActivePerceptionYaw()
        for k in range(5):
            tk = 1.0 + k * 0.1
            ap_ring.update_texture(tk, math.radians(90.0), {
                "t": tk, "tex": 65.0, "L": 60.0, "C": 68.0, "R": 62.0,
            })
            ap_ring.update_texture(tk + 0.05, math.radians(-90.0), {
                "t": tk + 0.05, "tex": 6.0, "L": 5.0, "C": 6.0, "R": 6.0,
            })
        # From heading 0.0 turning 180 deg with NO live ir_tex, ring must pick CW (+1) through East!
        self.assertEqual(ap_ring.choose_turn_dir(0.0, math.radians(-175.0), ir_tex=None, now_t=2.0), 1)
        # Return.step() uses L1 to pick CW (+1) when R >> L on a 180 deg turn
        ctrl = rth.Return(heading=0.0, height=1.5)
        bins = np.full(rth.NB, 450, dtype=np.uint16)
        cmd = ctrl.step(10.0, (-5.0, 0.0), 0.0, 1.5, bins,
                        pos_source="vio", vio_quality=92, n_feat=20, ir_tex=tex_r)
        self.assertGreater(float(cmd[3]), 0.0)
        self.assertEqual(ctrl._turn_dir, 1)

    def test_l2_predictive_yaw_and_speed_throttle_before_nfeat_drops(self):
        """Directional min(C, R_turn) < 30 scales yaw proactively; tex < 22 caps speed gently."""
        ap = npv.ActivePerceptionYaw()
        # High vio_q=95 and n_feat=25 (OpenVINS still healthy!), but right side is blank (R=9) and tex=12
        tex = {"t": 5.0, "tex": 12.0, "L": 55.0, "C": 40.0, "R": 9.0, "fast_n": 90.0, "grid_cov": 0.5, "clip": 0.02}
        # Turning CW (+1) enters blank R=9 -> must throttle yaw down sharply!
        res_cw = ap.evaluate(pos_source="vio", vio_quality=95, n_feat=25,
                             ir_tex=tex, now_t=5.0, yaw=0.0, yaw_rate_hint=1.0)
        # Turning CCW (-1) enters rich L=55 -> keeps full yaw scale!
        res_ccw = ap.evaluate(pos_source="vio", vio_quality=95, n_feat=25,
                              ir_tex=tex, now_t=5.0, yaw=0.0, yaw_rate_hint=-1.0)
        self.assertLess(res_cw["tex_yaw_scale"], 0.45)
        self.assertAlmostEqual(res_ccw["tex_yaw_scale"], 1.0, places=3)
        self.assertLess(res_cw["yaw_scale"], res_ccw["yaw_scale"])
        # Low overall tex=12 caps cruise speed smoothly below 1.0 (>= 0.50)
        self.assertLess(res_cw["speed_scale"], 0.75)
        self.assertGreaterEqual(res_cw["speed_scale"], 0.50)

    def test_l3_bounded_info_gain_yaw_bias_clamped_to_safe_cone(self):
        """L3 bias stays within +-20 deg and combined offset stays within +-35 deg D430 cone."""
        ap = npv.ActivePerceptionYaw()
        tex_r = {"t": 5.0, "tex": 30.0, "L": 0.0, "C": 10.0, "R": 200.0}
        tgt_r, bias_r = ap.apply_info_bias(0.0, tex_r)
        self.assertAlmostEqual(math.degrees(bias_r), 20.0, places=3)
        self.assertLessEqual(abs(math.degrees(npv.wrap_pi(tgt_r - 0.0))), 20.0 + 1e-3)

        tex_l = {"t": 5.0, "tex": 30.0, "L": 200.0, "C": 10.0, "R": 0.0}
        tgt_l, bias_l = ap.apply_info_bias(0.0, tex_l)
        self.assertAlmostEqual(math.degrees(bias_l), -20.0, places=3)
        self.assertLessEqual(abs(math.degrees(npv.wrap_pi(tgt_l - 0.0))), 20.0 + 1e-3)

        # Even if caller passes a 60 deg lookahead, clamp_to_safe_cone strictly enforces +-35 deg
        clamped = ap.clamp_to_safe_cone(0.0, math.radians(60.0))
        self.assertAlmostEqual(math.degrees(clamped), 35.0, places=3)
        clamped_neg = ap.clamp_to_safe_cone(0.0, math.radians(-50.0))
        self.assertAlmostEqual(math.degrees(clamped_neg), -35.0, places=3)

        # MissionNav step_exec plumbs ir_tex and stays within safe cone
        home = {"n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0, "valid": True}
        clear_bins = np.full(rth.NB, 500, dtype=np.uint16)
        nav = mn.MissionNav({"id": "ap_m", "frame": "home_ned", "tasks": [
            {"type": "goto", "n": 6.0, "e": 0.0, "agl": 1.05, "yaw_policy": "face_target"}
        ]})
        act = nav.step_exec({
            "t": 5.0, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "home": home, "bins": clear_bins, "bins_fresh": True, "fresh": True,
            "vio_source": "vio", "vio_q": 92, "vio_n_feat": 22, "ir_tex": tex_r,
        })
        self.assertTrue(act["meta"]["tex_fresh"])
        self.assertGreater(act["meta"]["yaw_bias_deg"], 5.0)
        self.assertLessEqual(abs(act["meta"]["yaw_bias_deg"]), 35.0)

    def test_l4_blind_yaw_freeze_and_lidar_odom_cap_in_mission_and_rth(self):
        """L4 strictly freezes yaw (0.00 rad/s) on holdover/none/land and caps lidar_odom <= 0.55."""
        home = {"n": 0.0, "e": 0.0, "d": 0.0, "h_ground": 0.0, "valid": True}
        clear_bins = np.full(rth.NB, 500, dtype=np.uint16)
        # MissionNav yaw_scan must emit exact 0.0 yaw_rate during holdover/none/land
        for blind_src in ("holdover", "none", "land"):
            nav = mn.MissionNav({"id": "bs", "frame": "home_ned", "tasks": [
                {"type": "yaw_scan", "sweep_deg": 360.0}
            ]})
            act = nav.step_exec({
                "t": 2.0, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 1.05, "home": home, "bins": clear_bins, "bins_fresh": True, "fresh": True,
                "vio_source": blind_src, "vio_q": 10, "vio_n_feat": 2,
            })
            self.assertEqual(act["yaw_rate"], 0.0, "yaw_scan spun during %s" % blind_src)
            self.assertEqual(act["meta"]["yaw_mode"], "frozen_blind")

        # MissionNav goto on lidar_odom caps yaw_scale <= 0.55
        nav_lo = mn.MissionNav({"id": "lo", "frame": "home_ned", "tasks": [
            {"type": "goto", "n": 0.0, "e": 6.0, "agl": 1.05}
        ]})
        act_lo = nav_lo.step_exec({
            "t": 2.0, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "home": home, "bins": clear_bins, "bins_fresh": True, "fresh": True,
            "vio_source": "lidar_odom", "vio_q": 80, "vio_n_feat": 20,
        })
        self.assertLessEqual(act_lo["meta"]["yaw_scale"], 0.55 + 1e-6)

        # rth.Return.step_exec plumbs ir_tex and keeps 0.00 deg blind yaw
        ctrl = rth.Return(heading=0.0, height=1.5)
        out = ctrl.step_exec({
            "t": 5.0, "pos_ned": (5.0, 0.0, -1.5), "yaw": 0.0, "h": 1.5,
            "bins": clear_bins, "home": home, "fresh": True,
            "vio_source": "holdover", "vio_q": 12, "vio_n_feat": 2,
            "ir_tex": {"t": 5.0, "tex": 50.0, "L": 10.0, "C": 40.0, "R": 80.0},
        })
        self.assertEqual(out["yaw_rate"], 0.0)
        self.assertEqual(out["meta"]["yaw_mode"], "frozen_blind")

    def test_ir_tex_stale_missing_nan_failsafe(self):
        """Stale (> 1.0 s), None, non-dict, future, NaN/Inf, negative fields never poison state."""
        ap = npv.ActivePerceptionYaw()
        bad_inputs = [
            None,
            "bad",
            {},
            {"t": 1.0, "tex": 40.0, "L": 40.0, "C": 40.0, "R": 40.0},  # stale (age 9 s)
            {"t": 15.0, "tex": 40.0, "L": 40.0, "C": 40.0, "R": 40.0},  # future clock jump
            {"t": float("nan"), "tex": 40.0},
            {"t": 10.0, "tex": 1e200, "L": 40.0, "C": 40.0, "R": 40.0},
            {"t": 10.0, "tex": float("nan"), "L": float("inf"), "C": -5.0, "R": None},
        ]
        for bad in bad_inputs:
            res = ap.evaluate(pos_source="vio", vio_quality=90, n_feat=20,
                              ir_tex=bad, now_t=10.0, yaw=0.0)
            self.assertFalse(res["tex_fresh"], "accepted bad ir_tex: %r" % (bad,))
            self.assertEqual(res["yaw_scale"], 1.0)
            self.assertEqual(res["speed_scale"], 1.0)
            self.assertEqual(res["yaw_bias_rad"], 0.0)
            self.assertTrue(np.all(np.isfinite(ap._ring)))


class TestTrackerAndDynamicC3BF(unittest.TestCase):
    def test_fov_edge_human_detected_while_yaw_clipped_table_rejected(self):
        """Fixes 63-65 / 7-9 blind spot: real entering human at +-40 deg is detected,
        while yaw-clipped static low table pinned to bins 7-8 yields 0 FPs."""
        # 1. Real human walking inward across +-40 deg (bins 7-8, constant drone yaw)
        bt = npv.LidarBystanderTracker()
        detected = False
        for k in range(6):
            tk = 1.0 + k * 0.1
            r_cm = int(round((3.40 - 1.2 * (k * 0.1)) * 100.0))
            b = np.full(npv.OBS_NB, 800, dtype=np.uint16)
            b[7] = r_cm
            b[8] = r_cm + 5
            dyn, _ = bt.update(tk, (0.0, 0.0), 0.0, b)
            if dyn:
                detected = True
                trails = bt.trail_points(dyn)
                self.assertGreaterEqual(len(trails), 2)
                break
        self.assertTrue(detected, "entering human at +35..40 deg (bins 7-8) was ignored!")

        # 2. Static low-table edge pinned to bins 7-8 during active yaw -> 0 FPs
        bt2 = npv.LidarBystanderTracker()
        for k in range(8):
            b_edge = np.full(npv.OBS_NB, 800, dtype=np.uint16)
            b_edge[7] = 280
            b_edge[8] = 285
            dyn_e, _ = bt2.update(1.0 + k * 0.1, (0.0, 0.0), math.radians(-k * 3.0), b_edge)
            self.assertEqual(dyn_e, [], "yaw-clipped static edge spawned false bystander!")

    def test_cbf_dynamic_c3bf_and_offcenter_narrow_corridor(self):
        """Dynamic C3BF forces immediate retreat/yield for head-on 1.2 m/s obstacle;
        off-center narrow corridor centers without fling or NaN."""
        cbf = npv.CbfQpSafetyFilter(hard_standoff=1.20, drone_radius_m=0.40, dyn_margin_m=0.50)
        open_bins = np.full(npv.OBS_NB, 500, dtype=np.uint16)
        dyn = [{"id": 1, "pn": 2.0, "pe": 0.0, "vn": -1.2, "ve": 0.0, "r": 0.30}]
        v_out, _, _, act = cbf.filter_vel_ned([0.6, 0.0], 0.0, open_bins, 1.0,
                                              dynamic_obs=dyn, pos_ne=(0.0, 0.0))
        self.assertTrue(act)
        self.assertLess(float(v_out[0]), 0.0, "C3BF did not brake/retreat from head-on human: %r" % (v_out,))

        # Off-center narrow corridor (left wall 1.00 m < 1.20 m, right wall 1.30 m > 1.20 m)
        bins_off = np.full(npv.OBS_NB, 500, dtype=np.uint16)
        bins_off[18] = 130  # right +90 deg
        bins_off[54] = 100  # left -90 deg
        v_corr, _, _, _ = cbf.filter_vel_ned([0.5, 0.0], 0.0, bins_off, 1.0)
        self.assertTrue(np.all(np.isfinite(v_corr)))
        self.assertGreater(float(v_corr[0]), 0.25, "narrow corridor deadlocked: %r" % (v_corr,))


if __name__ == "__main__":
    unittest.main()
