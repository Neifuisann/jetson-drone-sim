#!/usr/bin/env python3
"""Unit and offline A/B verification tests for scripts/rl_px4_sitl_bench.py.

Verifies:
  - All 6 2.5D indoor scenarios are provably BFS-solvable at >= 0.65 m physical clearance
    (>= 2.10 m navigable corridor width for the 0.80 m Tarot T810 + 0.95 m safety standoff).
  - 2.5D sensor physics: 0.65 m low tables are invisible to 1.05 m horizontal 2D lidar
    and detected strictly inside the forward +-40 deg D430 depth cone.
  - Policy resolution auto-discovers baseline_90m + run_v2_200m (and supports drop-in
    run_v3_350m / custom --policy checkpoints + --include-raw + --shield-standoff).
  - Live PX4 v1.18 + Gazebo Harmonic SITL staging (`--sitl --dry-run-stage`): strips
    libGstCameraSystem.so from server.config, generates valid Gazebo SDF with exact
    NED->ENU coordinate mapping and 0.65 m low tables, stages in /dev/shm/tmp, and
    cleans up all temporary directories cleanly without spawning Gazebo.
  - Offline closed-loop A/B execution through OffboardExecutive + GeneralNavController +
    SafetyShield + MissionNav produces zero contacts, strict RFC-8259 JSON, and zero
    ResourceWarnings.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest -v real/laptop/test_rl_px4_bench.py
"""
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (ROOT / "scripts", ROOT / "real/jetson", ROOT / "real/loopclose", ROOT):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

import rl_px4_sitl_bench as bench  # noqa: E402
import rl_policy_np as rp  # noqa: E402


class TestScenarioGeometryAndSensors(unittest.TestCase):
    def test_all_scenarios_bfs_solvable_0p65m(self):
        self.assertEqual(len(bench.SCENARIO_NAMES), 6)
        for name in bench.SCENARIO_NAMES:
            sc = bench.get_scenario(name)
            self.assertEqual(sc["name"], name)
            self.assertGreaterEqual(len(sc["goals_ned"]), 1)
            self.assertGreaterEqual(bench.clearance_m((0.0, 0.0), sc["boxes"]), 0.65, msg=name)
            ok, msg = bench.verify_scenario_solvable(sc, min_clearance_m=0.65, res=0.15)
            self.assertTrue(ok, msg="scenario %s failed BFS >=0.65m: %s" % (name, msg))

    def test_unknown_scenario_raises(self):
        with self.assertRaises(ValueError):
            bench.get_scenario("nonexistent_scenario")

    def test_low_table_invisible_to_lidar_visible_to_depth(self):
        # Single 0.65 m low table 2.0 m directly North of drone at h = 1.05 m
        table = np.array([[2.25, 0.0, 0.25, 0.45, 0.65]], dtype=float)
        h = 1.05
        lid_obs = table[table[:, 4] > h + 0.07]
        self.assertEqual(len(lid_obs), 0)
        r_lid = bench.ray_scan(np.array([0.0, 0.0]), 0.0, lid_obs, np.array([0.0]), rmax=8.0)
        self.assertAlmostEqual(float(r_lid[0]), 8.0, places=3)

        # Facing North (yaw = 0): forward D430 depth cone sees table at ~2.0 m (200 cm)
        rng = np.random.RandomState(42)
        bins_fwd = bench.synth_obstacle_bins72(np.array([0.0, 0.0]), 0.0, h, table, rng)
        self.assertEqual(len(bins_fwd), 72)
        self.assertGreaterEqual(int(bins_fwd[0]), 185)
        self.assertLessEqual(int(bins_fwd[0]), 215)

        # Facing South (yaw = pi): table is behind drone -> outside +-35 deg D430 depth cone
        # and below 1.05 m lidar plane -> rear bin 36 must report clear (> 500 cm)
        bins_rev = bench.synth_obstacle_bins72(np.array([0.0, 0.0]), math.pi, h, table, rng)
        self.assertGreater(int(bins_rev[36]), 500)

        # Close-range D430 vertical-FOV blind zone (0.90 m < ~1.29 m): table drops below camera
        # bottom edge, so live depth+lidar reports clear (> 500 cm) — requiring RL-MEM-01 memory!
        bins_vfov_blind = bench.synth_obstacle_bins72(np.array([1.10, 0.0]), 0.0, h, table, rng)
        self.assertGreater(int(bins_vfov_blind[0]), 500)

    def test_vio_drift_and_rth_contracts(self):
        sc_drift = bench.get_scenario("vio_drift_0p8m")
        self.assertAlmostEqual(float(np.linalg.norm(sc_drift["drift_ned"])), 0.80, places=6)
        self.assertGreater(abs(float(sc_drift["yaw_bias_rad"])), 0.01)

        sc_rth = bench.get_scenario("rth_cluttered_return")
        self.assertEqual(tuple(sc_rth["goals_ned"][-1][:2]), (0.0, 0.0))
        self.assertAlmostEqual(float(np.linalg.norm(sc_rth["drift_ned"])), 0.30, places=6)


class TestControllerResolution(unittest.TestCase):
    def test_auto_discovers_baseline_run_v2_and_mission(self):
        ctrls = bench.resolve_controllers(include_mission=True, include_raw=False)
        names = [c["name"] for c in ctrls]
        self.assertIn("baseline_90m_sh92", names)
        self.assertIn("run_v2_200m_sh92", names)
        self.assertIn("mission_astar", names)

    def test_custom_policy_drop_in_and_raw_mode(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_rl_pol_", dir=bench.shm_tmp_base()))
        try:
            fake_v3 = tmp / "rd_nav_policy.npz"
            shutil.copy2(ROOT / "rl/general_nav_policy.npz", fake_v3)
            ctrls = bench.resolve_controllers(
                policy_specs=["run_v3_350m=%s" % fake_v3],
                include_mission=False,
                include_raw=True,
                shield_standoff=0.78,
                vmax=0.80,
            )
            self.assertEqual([c["name"] for c in ctrls], ["run_v3_350m_sh78", "run_v3_350m_raw"])
            self.assertTrue(ctrls[0]["use_shield"])
            self.assertAlmostEqual(ctrls[0]["shield_kw"]["hard_standoff"], 0.78)
            self.assertFalse(ctrls[1]["use_shield"])

            sc = bench.get_scenario("u_trap_detour")
            c_sh = bench.build_controller_for_scenario(ctrls[0], sc, home_n=1.0, home_e=-0.5)
            c_raw = bench.build_controller_for_scenario(ctrls[1], sc, home_n=1.0, home_e=-0.5)
            self.assertIsNotNone(c_sh.shield)
            self.assertAlmostEqual(c_sh.shield.hard_standoff, 0.78)
            self.assertIsNone(c_raw.shield)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_missing_policy_raises(self):
        with self.assertRaises(FileNotFoundError):
            bench.resolve_controllers(policy_specs=["missing=/dev/shm/does_not_exist_999.npz"])


class TestSitlStagingAndSafetyInvariants(unittest.TestCase):
    def test_nogst_config_strips_gstcamera_plugin(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_nogst_", dir=bench.shm_tmp_base()))
        try:
            src_cfg = tmp / "orig_server.config"
            src_cfg.write_text(
                """<server_config>
  <plugins>
    <plugin entity_name="*" entity_type="world" filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin entity_name="*" entity_type="world" filename="libGstCameraSystem.so" name="custom::GstCameraSystem"/>
    <plugin entity_name="*" entity_type="world" filename="libOpticalFlowSystem.so" name="custom::OpticalFlowSystem"/>
  </plugins>
</server_config>
""",
                encoding="utf-8",
            )
            gz_env = tmp / "gz_env.sh"
            gz_env.write_text('export PX4_GZ_SERVER_CONFIG="%s"\n' % src_cfg, encoding="utf-8")

            dst_cfg = tmp / "stripped.config"
            out_path = bench.write_nogst_server_config(dst_cfg, gz_env_path=gz_env)
            txt = out_path.read_text(encoding="utf-8")
            self.assertNotIn("gstcamera", txt.lower())
            root = ET.fromstring(txt)
            filenames = [p.get("filename") for p in root.findall("./plugins/plugin")]
            self.assertIn("gz-sim-physics-system", filenames)
            self.assertIn("libOpticalFlowSystem.so", filenames)
            self.assertNotIn("libGstCameraSystem.so", filenames)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_write_bench_world_sdf_and_low_table_height(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_sdf_", dir=bench.shm_tmp_base()))
        try:
            sc = bench.get_scenario("low_table_slalom")
            wname, sdf_path = bench.write_bench_world(tmp, sc)
            self.assertEqual(wname, "rl_bench_low_table_slalom")
            self.assertTrue(sdf_path.is_file())

            tree = ET.parse(str(sdf_path))
            world = tree.find("world")
            self.assertEqual(world.get("name"), wname)
            room = world.find("./model[@name='room']")
            self.assertIsNotNone(room)
            links = {lk.get("name"): lk for lk in room.findall("link")}
            self.assertIn("floor", links)
            self.assertEqual(sum(1 for k in links if k.startswith("obs")), len(sc["boxes"]))

            # Verify one of the 0.65 m low tables has pose z=0.325 and box size z=0.65
            low_table_found = False
            for idx, (n, e, hn, he, top_z) in enumerate(sc["boxes"]):
                if abs(top_z - 0.65) < 1e-6:
                    lk = links["obs%d" % idx]
                    pose = [float(v) for v in lk.find("pose").text.split()]
                    # Gazebo (x=East, y=North, z=top_z/2)
                    self.assertAlmostEqual(pose[0], float(e), places=3)
                    self.assertAlmostEqual(pose[1], float(n), places=3)
                    self.assertAlmostEqual(pose[2], 0.325, places=3)
                    low_table_found = True
            self.assertTrue(low_table_found)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sitl_dry_run_stage_cleans_up_shm_dirs(self):
        tmp_out = Path(tempfile.mkdtemp(prefix="test_sitl_out_", dir=bench.shm_tmp_base()))
        shm_base = Path(bench.shm_tmp_base())
        before_px4 = set(p.name for p in shm_base.glob("px4_rlbench_*"))
        before_world = set(p.name for p in shm_base.glob("rl_world_*"))
        try:
            sc = bench.get_scenario("cluttered_room")
            ctrls = bench.resolve_controllers(include_mission=True, include_raw=False)
            for cs in (ctrls[0], ctrls[-1]):
                r = bench.run_sitl_episode(None, cs, sc, tmp_out, instance=9, dry_run_stage=True, ev_aid=True)
                self.assertTrue(r["passed"])
                self.assertTrue(r["nogst_verified"])
                self.assertTrue(r["ev_aid_enabled"])
                self.assertGreater(r["sdf_bytes"], 1000)
                self.assertEqual(r["engine"], "px4-v118-gazebo-dry-stage")
            r_noev = bench.run_sitl_episode(None, ctrls[0], sc, tmp_out, instance=9, dry_run_stage=True, ev_aid=False)
            self.assertFalse(r_noev["ev_aid_enabled"])
            after_px4 = set(p.name for p in shm_base.glob("px4_rlbench_*"))
            after_world = set(p.name for p in shm_base.glob("rl_world_*"))
            self.assertEqual(after_px4 - before_px4, set())
            self.assertEqual(after_world - before_world, set())
        finally:
            shutil.rmtree(tmp_out, ignore_errors=True)

    def test_send_ev_position_frame_drift_and_px4_covariance(self):
        # 1) Verify keyword covariance= arg + exact NED frame & drift math via mock
        sent = []

        class _FakeMavInner(object):
            def vision_position_estimate_send(self, usec, x, y, z, roll, pitch, yaw, covariance=None):
                sent.append((usec, x, y, z, roll, pitch, yaw, list(covariance)))

        class _FakeMav(object):
            mav = _FakeMavInner()

        bench.send_ev_position(
            _FakeMav(), boot_s=12.5, rel_gt_xy=np.array([3.0, -1.2]), rel_gt_z=1.05,
            drift_vec=np.array([0.64, -0.48]), drift_frac=0.5, yaw_rad=0.25, pos_var=0.0025,
        )
        self.assertEqual(len(sent), 1)
        usec, x, y, z, roll, pitch, yaw, cov = sent[0]
        self.assertEqual(usec, 12500000)
        self.assertAlmostEqual(x, 3.32, places=6)   # 3.0 + 0.64 * 0.5
        self.assertAlmostEqual(y, -1.44, places=6)  # -1.2 - 0.48 * 0.5
        self.assertAlmostEqual(z, -1.05, places=6)  # NED Down = -z_up
        self.assertAlmostEqual(yaw, 0.25, places=6)
        self.assertEqual(len(cov), 21)
        self.assertAlmostEqual(cov[0], 0.0025, places=6)
        self.assertAlmostEqual(cov[6], 0.0025, places=6)
        self.assertAlmostEqual(cov[11], 100.0, places=6)
        self.assertAlmostEqual(cov[15], 1.0, places=6)
        self.assertAlmostEqual(cov[18], 1.0, places=6)
        self.assertAlmostEqual(cov[20], 1.0, places=6)

        # 2) Verify REAL pymavlink MAVLink 2.0 wire encoding + decoding (catches MAVLINK20 unset v10 bug!)
        self.assertEqual(os.environ.get("MAVLINK20"), "1")
        from pymavlink import mavutil
        self.assertTrue(mavutil.mavlink20(), "pymavlink did not load MAVLink 2.0 dialect!")

        class _WireBuf(object):
            def __init__(self):
                self.buf = bytearray()

            def write(self, data):
                self.buf.extend(data)

        wire = _WireBuf()

        class _RealMavWrap(object):
            mav = mavutil.mavlink.MAVLink(wire)

        bench.send_ev_position(
            _RealMavWrap(), boot_s=12.5, rel_gt_xy=np.array([3.0, -1.2]), rel_gt_z=1.05,
            drift_vec=np.array([0.64, -0.48]), drift_frac=0.5, yaw_rad=0.25, pos_var=0.0025,
        )
        self.assertGreater(len(wire.buf), 0)
        self.assertEqual(wire.buf[0], 0xFD, "Expected MAVLink 2.0 magic byte 0xFD (got 0x%02X)" % wire.buf[0])
        parser = mavutil.mavlink.MAVLink(None)
        decoded = None
        for byte in wire.buf:
            m = parser.parse_char(bytes([byte]))
            if m is not None:
                decoded = m
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.get_type(), "VISION_POSITION_ESTIMATE")
        self.assertEqual(decoded.usec, 12500000)
        self.assertAlmostEqual(decoded.x, 3.32, places=4)
        self.assertAlmostEqual(decoded.y, -1.44, places=4)
        self.assertAlmostEqual(decoded.z, -1.05, places=4)
        self.assertAlmostEqual(decoded.yaw, 0.25, places=4)
        self.assertEqual(len(decoded.covariance), 21)
        self.assertAlmostEqual(decoded.covariance[0], 0.0025, places=5)
        self.assertAlmostEqual(decoded.covariance[6], 0.0025, places=5)
        self.assertAlmostEqual(decoded.covariance[11], 100.0, places=3)
        self.assertAlmostEqual(decoded.covariance[15], 1.0, places=5)
        self.assertAlmostEqual(decoded.covariance[18], 1.0, places=5)
        self.assertAlmostEqual(decoded.covariance[20], 1.0, places=5)

    def test_strip_ros_env_clears_ros_vars(self):
        env = {
            "PATH": "/opt/ros/jazzy/bin:/usr/bin:/bin",
            "LD_LIBRARY_PATH": "/opt/ros/jazzy/lib:/home/u/ros2_ws/install/lib:/usr/lib",
            "ROS_DISTRO": "jazzy",
            "PYTHONPATH": "/opt/ros/jazzy/lib/python",
            "GZ_CONFIG_PATH": "/opt/ros/jazzy/share/gz",
            "HOME": "/tmp",
        }
        cleaned = bench.strip_ros_env(env)
        self.assertEqual(cleaned["PATH"], "/usr/bin:/bin")
        self.assertEqual(cleaned["LD_LIBRARY_PATH"], "/usr/lib")
        self.assertNotIn("ROS_DISTRO", cleaned)
        self.assertNotIn("PYTHONPATH", cleaned)
        self.assertNotIn("GZ_CONFIG_PATH", cleaned)
        self.assertEqual(cleaned["HOME"], "/tmp")


class TestOfflineClosedLoopAB(unittest.TestCase):
    def test_offline_ab_rl_and_mission_zero_contacts(self):
        ctrls = bench.resolve_controllers(include_mission=True, include_raw=False)
        by_name = {c["name"]: c for c in ctrls}
        results = []
        for sc_name in ("u_trap_detour", "vio_drift_0p8m", "corridor_bend"):
            sc = bench.get_scenario(sc_name)
            for cname in ("baseline_90m_sh92", "run_v2_200m_sh92", "mission_astar"):
                r = bench.run_offline_episode(by_name[cname], sc, seed=0)
                results.append(r)
                self.assertEqual(r["contacts"], 0, msg="%s/%s had contact" % (cname, sc_name))
                self.assertGreater(r["min_clearance_m"], 0.30, msg="%s/%s clearance too low" % (cname, sc_name))
                self.assertLess(r["step_cpu_med_ms"], 25.0, msg="%s/%s too slow for 20 Hz" % (cname, sc_name))

        # Both shielded RL policies must solve u_trap_detour, vio_drift_0p8m, and corridor_bend
        res_map = {(r["controller"], r["scenario"]): r for r in results}
        for cname in ("baseline_90m_sh92", "run_v2_200m_sh92"):
            for sc_name in ("u_trap_detour", "vio_drift_0p8m", "corridor_bend"):
                self.assertTrue(res_map[(cname, sc_name)]["passed"], msg="%s failed %s" % (cname, sc_name))

        # Strict RFC-8259 JSON summary & table formatting (no NaN/Inf)
        summary = bench.summarize_results(results)
        table = bench.format_summary_table(summary, ["u_trap_detour", "vio_drift_0p8m", "corridor_bend"])
        self.assertIn("baseline_90m_sh92", table)
        self.assertIn("run_v2_200m_sh92", table)
        self.assertIn("mission_astar", table)
        encoded = json.dumps({"summary": summary, "results": results}, allow_nan=False)
        self.assertGreater(len(encoded), 100)

    def test_cbf_qp_shield_unlocks_v4_cluttered_room_and_low_table(self):
        ctrls = bench.resolve_controllers(include_mission=False, include_raw=False)
        by_name = {c["name"]: c for c in ctrls}
        targets = [c for c in ("baseline_90m_sh92", "run_v4_400m_sh92") if c in by_name]
        self.assertIn("baseline_90m_sh92", targets)
        for cname in targets:
            for sc_name in ("cluttered_room", "low_table_slalom"):
                r = bench.run_offline_episode(by_name[cname], bench.get_scenario(sc_name), seed=0)
                self.assertTrue(r["passed"], msg="%s failed %s under CBF-QP shield" % (cname, sc_name))
                self.assertEqual(r["contacts"], 0, msg="%s/%s had contact" % (cname, sc_name))
                self.assertGreaterEqual(
                    r["min_clearance_m"], 0.45,
                    msg="%s/%s clearance %.3f m < 0.45 m" % (cname, sc_name, r["min_clearance_m"]),
                )

    def test_recurrent_gru_auto_detection_shield_reset_and_dry_stage(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_gru_bench_", dir=bench.shm_tmp_base()))
        try:
            rng = np.random.default_rng(77)
            E, H, D = 128, 128, 128
            for arch_tag in ("gru_v5", "gru"):
                npz_p = tmp / ("mock_%s.npz" % arch_tag)
                np.savez(
                    str(npz_p),
                    arch=np.array(arch_tag),
                    obs_mean=np.zeros(81, dtype=np.float32),
                    obs_std=np.ones(81, dtype=np.float32),
                    enc_w=rng.normal(0, 0.05, size=(E, 81)).astype(np.float32),
                    enc_b=np.zeros(E, dtype=np.float32),
                    gru_w_ih=rng.normal(0, 0.05, size=(3 * H, E)).astype(np.float32),
                    gru_b_ih=np.zeros(3 * H, dtype=np.float32),
                    gru_w_hh=rng.normal(0, 0.05, size=(3 * H, H)).astype(np.float32),
                    gru_b_hh=np.zeros(3 * H, dtype=np.float32),
                    head_w0=rng.normal(0, 0.05, size=(D, E + H)).astype(np.float32),
                    head_b0=np.zeros(D, dtype=np.float32),
                    head_w1=rng.normal(0, 0.02, size=(2, D)).astype(np.float32),
                    head_b1=np.array([0.4, 0.0], dtype=np.float32),
                    meta=np.array("mock_" + arch_tag),
                )
                self.assertTrue(bench.is_recurrent_gru_npz(str(npz_p)))
                ctrls = bench.resolve_controllers(
                    policy_specs=["mock_%s=%s" % (arch_tag, npz_p)],
                    include_mission=False,
                    include_raw=False,
                )
                self.assertEqual(len(ctrls), 1)
                sc = bench.get_scenario("vio_drift_0p8m")
                ctl = bench.build_controller_for_scenario(ctrls[0], sc)
                # Must wire production SafetyShield(mode='cbf_qp') + RL-MEM-01 DepthObstacleMemory + zeroed h
                self.assertIsNotNone(ctl.shield)
                self.assertEqual(ctl.shield.mode, "cbf_qp")
                self.assertIsNotNone(ctl.depth_mem)
                self.assertEqual(float(np.linalg.norm(ctl.policy.h)), 0.0)
                obs = {
                    "t": 1.0, "fresh": True, "pilot_override": False,
                    "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                    "yaw": 0.0, "roll": 0.0, "pitch": 0.0, "h": 1.05,
                    "bins": np.full(72, 400, dtype=np.uint16),
                }
                act1 = ctl.step_exec(obs)
                self.assertEqual(act1["mode"], "vel_ned")
                self.assertGreater(float(np.linalg.norm(ctl.policy.h)), 1e-4)
                # Explicit reset() clears recurrent hidden state cleanly
                ctl.reset()
                self.assertEqual(float(np.linalg.norm(ctl.policy.h)), 0.0)
                # Offline episode + SITL dry-run-stage both succeed with 0 contacts & finite metrics
                r_off = bench.run_offline_episode(ctrls[0], sc, seed=0)
                self.assertEqual(r_off["contacts"], 0)
                self.assertTrue(math.isfinite(r_off["min_clearance_m"]))
                r_dry = bench.run_sitl_episode(None, ctrls[0], sc, tmp / ("out_" + arch_tag), instance=9, dry_run_stage=True)
                self.assertTrue(r_dry["passed"] and r_dry["nogst_verified"])
            # Confirm baseline MLP policy is NOT classified as recurrent GRU
            self.assertFalse(bench.is_recurrent_gru_npz(str(bench.ROOT / "rl/general_nav_policy.npz")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_pilot_override_zero_tick_cancel_latches(self):
        sc = bench.get_scenario("vio_drift_0p8m")
        ctrls = bench.resolve_controllers(include_mission=False, include_raw=False)
        ctrl = bench.build_controller_for_scenario(ctrls[0], sc)
        obs = {
            "pilot_override": True,
            "fresh": True,
            "pos_ned": (0.0, 0.0, -0.85),
            "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0,
            "h": 1.05,
            "bins": np.full(72, 400, dtype=np.uint16),
        }
        act1 = ctrl.step_exec(obs)
        self.assertEqual(act1["mode"], "cancel")
        self.assertEqual(act1["reason"], "pilot_override")
        self.assertEqual((act1["vn"], act1["ve"], act1["vd"]), (0.0, 0.0, 0.0))

        # Even if pilot_override clears next tick, controller remains latched cancelled
        obs2 = dict(obs, pilot_override=False)
        act2 = ctrl.step_exec(obs2)
        self.assertEqual(act2["mode"], "cancel")

    def test_cli_offline_json_and_sitl_dry_stage(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_cli_bench_", dir=bench.shm_tmp_base()))
        try:
            out_off = tmp / "off"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bench.main([
                    "--offline",
                    "--scenarios", "vio_drift_0p8m",
                    "--json",
                    "--out", str(out_off),
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["mode"], "offline")
            self.assertTrue((out_off / "results.json").is_file())
            self.assertEqual(payload["scenarios"], ["vio_drift_0p8m"])

            out_sitl = tmp / "sitl"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = bench.main([
                    "--sitl",
                    "--dry-run-stage",
                    "--scenarios", "low_table_slalom",
                    "--json",
                    "--out", str(out_sitl),
                ])
            self.assertEqual(rc2, 0)
            payload2 = json.loads(buf2.getvalue())
            self.assertEqual(payload2["mode"], "sitl-dry-stage")
            self.assertTrue(all(r["passed"] and r["nogst_verified"] for r in payload2["results"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
