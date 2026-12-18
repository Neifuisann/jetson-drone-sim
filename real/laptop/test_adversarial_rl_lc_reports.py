#!/usr/bin/env python3
"""Adversarial regression & fuzz suite for RL shadow policy, loop-closure & flight reports.

Covers all 7 Track-3 files:
  - real/jetson/rl_policy_np.py
  - real/jetson/rl_shadow.py
  - real/loopclose/fuse.py
  - real/loopclose/lc.py
  - real/laptop/px4_log_metrics.py
  - real/laptop/flight_report.py
  - real/laptop/esc_thermal_model.py

Run with ResourceWarning-as-error:
  python3 -W error::ResourceWarning -m unittest -v real/laptop/test_adversarial_rl_lc_reports.py
"""
import ast
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest
import warnings

import numpy as np
from scipy.spatial.transform import Rotation as Rot

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LAPTOP_DIR = os.path.join(REPO, "real", "laptop")
LOOPCLOSE_DIR = os.path.join(REPO, "real", "loopclose")
for _d in (JETSON_DIR, LAPTOP_DIR, LOOPCLOSE_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

ELEVEN_LOGS = [
    ("log13", os.path.join(REPO, "data_bench/fclog/fc_20261215/log13_20000101_070700.ulg")),
    ("log17", os.path.join(REPO, "data_bench/fclog/fc_20261216/log17_20000101_070604.ulg")),
    ("log19", os.path.join(REPO, "data_bench/fclog/fc_20261216_2/log19_20000101_070430.ulg")),
    ("log20", os.path.join(REPO, "data_bench/fclog/fc_20261216_3/log20_20000101_070404.ulg")),
    ("log25", os.path.join(REPO, "data_bench/fclog/fc_20261216_4/log25_20000101_070206.ulg")),
    ("log26", os.path.join(REPO, "data_bench/fclog/fc_20261216_6/log26_20000101_070456.ulg")),
    ("log27", os.path.join(REPO, "data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg")),
    ("log79", os.path.join(REPO, "data_bench/fclog/log79_20000101_000158.ulg")),
    ("log80", os.path.join(REPO, "data_bench/fclog/log80_20000101_000226.ulg")),
    ("log85", os.path.join(REPO, "data_bench/fclog/log85_20000101_070920.ulg")),
    ("log140", os.path.join(REPO, "data_bench/fclog/log140_20000101_070934.ulg")),
]


def _make_dummy_policy_npz(path, obs_mean=None, obs_std=None, W0=None, b0=None, W1=None, b1=None,
                           obs_clip=5.0, n_layers=2, meta="test_pol"):
    import rl_policy_np as rp
    np.savez(
        path,
        obs_mean=np.zeros(rp.OBS_DIM, np.float32) if obs_mean is None else np.asarray(obs_mean, np.float32),
        obs_std=np.ones(rp.OBS_DIM, np.float32) if obs_std is None else np.asarray(obs_std, np.float32),
        obs_clip=np.float32(obs_clip),
        n_layers=np.int32(n_layers),
        W0=np.zeros((8, rp.OBS_DIM), np.float32) if W0 is None else np.asarray(W0, np.float32),
        b0=np.zeros(8, np.float32) if b0 is None else np.asarray(b0, np.float32),
        W1=np.zeros((2, 8), np.float32) if W1 is None else np.asarray(W1, np.float32),
        b1=np.array([0.5, 0.0], np.float32) if b1 is None else np.asarray(b1, np.float32),
        meta=np.array(meta),
    )


def _fake_ulog(topics, params=None, start_us=0, last_us=60000000, dropouts=None, logged_messages=None):
    data_list = []
    for (name, multi_id), data in topics.items():
        arr_dict = {k: np.asarray(v) for k, v in data.items()}
        data_list.append(types.SimpleNamespace(name=name, multi_id=multi_id, data=arr_dict))

    class _FakeULog:
        def __init__(self):
            self.data_list = data_list
            self.initial_parameters = dict(params or {})
            self.start_timestamp = int(start_us)
            self.last_timestamp = int(last_us)
            self.dropouts = list(dropouts or [])
            self.logged_messages = list(logged_messages or [])

        def get_dataset(self, name, multi_instance=0):
            for d in self.data_list:
                if d.name == name and d.multi_id == multi_instance:
                    return d
            raise KeyError(name)

    return _FakeULog()


class TestPy36AndShadowSafety(unittest.TestCase):
    PY36_FILES = [
        os.path.join(JETSON_DIR, "rl_policy_np.py"),
        os.path.join(JETSON_DIR, "rl_shadow.py"),
        os.path.join(LOOPCLOSE_DIR, "fuse.py"),
        os.path.join(LOOPCLOSE_DIR, "lc.py"),
        os.path.join(LOOPCLOSE_DIR, "sp_onnx.py"),
    ]

    def test_py36_strict_ast_and_stdlib_compat(self):
        """All Jetson + loopclose files must parse with Python 3.6 AST and avoid Py3.7+/NumPy1.16+ traps."""
        fstring_eq_re = re.compile(r'f(["\']).*\{[^}]*=[^=][^}]*\}.*\1')
        for path in self.PY36_FILES:
            with open(path, encoding="utf-8") as fp:
                src = fp.read()
            tree = ast.parse(src, filename=path, feature_version=(3, 6))
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.NamedExpr, "walrus in %s" % path)
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertFalse(a.name.startswith("pymavlink"), "pymavlink in %s" % path)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("pymavlink"), "pymavlink in %s" % path)
                # Catch Python 3.7+ add_subparsers(..., required=True)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "add_subparsers":
                        kws = {kw.arg for kw in node.keywords}
                        self.assertNotIn("required", kws, "add_subparsers(required=...) is Py3.7+ in %s" % path)
                    # Catch NumPy 1.16+ np.diff(..., prepend=...)
                    if node.func.attr == "diff":
                        kws = {kw.arg for kw in node.keywords}
                        self.assertNotIn("prepend", kws, "np.diff(prepend=...) is NumPy 1.16+ in %s" % path)
                        self.assertNotIn("append", kws, "np.diff(append=...) is NumPy 1.16+ in %s" % path)
            self.assertIsNone(fstring_eq_re.search(src), "f-string '=' in %s" % path)

    def test_rl_shadow_strict_shadow_only_safety_invariant(self):
        """rl_shadow.py MUST NEVER create publishers, open sockets/serial, or reference /fmu/in/."""
        path = os.path.join(JETSON_DIR, "rl_shadow.py")
        with open(path, encoding="utf-8") as fp:
            src = fp.read()
        tree = ast.parse(src, filename=path, feature_version=(3, 6))
        forbidden_imports = {"socket", "serial", "pymavlink", "urllib", "http"}
        forbidden_attrs = {"create_publisher", "create_client", "publish", "sendto", "send"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertNotIn(a.name.split(".")[0], forbidden_imports, "forbidden import %s" % a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden_imports, "forbidden import %s" % node.module)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden_attrs, "forbidden publisher/IO attr %s" % node.attr)
        for tok in ("/fmu/in/", "TrajectorySetpoint", "OffboardControlMode", "VehicleCommand",
                    "SET_POSITION_TARGET", "create_publisher"):
            self.assertNotIn(tok, src, "forbidden FC command token %r in rl_shadow.py" % tok)


class TestRLPolicyAdversarial(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="rl_adv_")
        self.pol_path = os.path.join(self.td, "pol.npz")
        _make_dummy_policy_npz(self.pol_path)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_policy_closes_npz_no_resource_warning(self):
        import gc
        import rl_policy_np as rp
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ResourceWarning)
            pol = rp.Policy(self.pol_path)
            del pol
            gc.collect()
        res_warns = [x for x in w if issubclass(x.category, ResourceWarning)]
        self.assertEqual(len(res_warns), 0, "Policy leaked NpzFile handle: %s" % res_warns)

    def test_policy_zero_std_and_nan_obs_and_corrupt_weights(self):
        import rl_policy_np as rp
        # 1) obs_std with zeros must NOT produce NaN/Inf or ZeroDivisionWarning
        p_zero = os.path.join(self.td, "zero_std.npz")
        _make_dummy_policy_npz(p_zero, obs_std=np.zeros(rp.OBS_DIM, np.float32))
        pol = rp.Policy(p_zero)
        out = pol(np.zeros(rp.OBS_DIM, np.float32))
        self.assertTrue(np.all(np.isfinite(out)), "zero obs_std caused non-finite output: %s" % out)
        # 2) NaN / Inf observations must NOT poison policy output
        for bad in (np.full(rp.OBS_DIM, np.nan, np.float32),
                    np.full(rp.OBS_DIM, np.inf, np.float32),
                    np.full(rp.OBS_DIM, -np.inf, np.float32)):
            a = pol(bad)
            self.assertEqual(a.shape, (rp.ACT_DIM,))
            self.assertTrue(np.all(np.isfinite(a)), "non-finite obs produced %s" % a)
            self.assertTrue(np.all(np.abs(a) <= 1.0))
        # 3) Corrupted checkpoint with NaN weights rejected at load time
        p_nan = os.path.join(self.td, "nan_w.npz")
        w0_bad = np.zeros((8, rp.OBS_DIM), np.float32)
        w0_bad[0, 0] = np.nan
        _make_dummy_policy_npz(p_nan, W0=w0_bad)
        with self.assertRaises(ValueError):
            rp.Policy(p_nan)
        # 4) Runtime weight mutation still fail-safes to finite [0, 0]
        pol.W[0][0, 0] = np.nan
        a_mut = pol(np.ones(rp.OBS_DIM, np.float32))
        self.assertTrue(np.all(np.isfinite(a_mut)))
        np.testing.assert_allclose(a_mut, [0.0, 0.0])

    def test_build_obs_and_action_to_vel_nan_inf_negative_guard(self):
        import rl_policy_np as rp
        db_nan = np.full(rp.N_DEPTH, np.nan)
        db_nan[0] = -2.0
        lb_nan = np.full(rp.N_LIDAR, np.nan)
        lb_nan[0] = -5.0
        o = rp.build_obs(
            [np.nan, 0.0], [np.inf, -np.inf], np.nan, np.nan, np.inf,
            (np.nan, 1.0, rp.PLANE, np.nan, 0.0, 1.0), (1.0, np.inf, rp.FINAL, 0, 0, 0),
            np.nan, [np.nan, np.inf], db_nan, lb_nan,
        )
        self.assertEqual(o.shape, (rp.OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(o)), "build_obs leaked non-finite entries: %s" % np.where(~np.isfinite(o)))
        self.assertTrue(np.all((o[16:48] >= 0.0) & (o[16:48] <= 1.0)))
        self.assertTrue(np.all((o[48:80] >= 0.0) & (o[48:80] <= 1.0)))
        # action_to_vel NaN, negative vmax, inf vmax
        for act, vm in (([np.nan, 0.5], 1.0), ([0.5, 0.5], -1.0), ([0.5, 0.5], np.inf), ([np.inf, 0.0], 1.0)):
            v = rp.action_to_vel(act, vm)
            self.assertTrue(np.all(np.isfinite(v)), "action_to_vel(%s, %s) -> %s" % (act, vm, v))
            if np.isfinite(vm) and vm >= 0:
                self.assertLessEqual(float(np.hypot(v[0], v[1])), vm + 1e-6)
            else:
                np.testing.assert_allclose(v, [0.0, 0.0])

    def test_depth_bins_and_lidar_bins_adversarial_inputs(self):
        import rl_policy_np as rp
        db = rp.DepthBins(385.0, 385.0, 320.0, 240.0, 640, 480, step=4)
        # Mismatched resolution (e.g. 240x424) and empty image must not crash
        b_mis = db.bins(np.full((240, 424), 2.0, np.float32), 0.0, 0.0, 1.5)
        self.assertEqual(b_mis.shape, (rp.N_DEPTH,))
        b_empty = db.bins(np.zeros((0, 0), np.float32), 0.0, 0.0, 1.5)
        self.assertTrue(np.all(np.isinf(b_empty)))
        # NaN roll/pitch/hagl must not blind wall right ahead or emit cast warning
        z_wall = np.full((480, 640), 1.5, np.float32)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            b_nan_att = db.bins(z_wall, float("nan"), float("inf"), float("nan"))
        self.assertTrue(np.any(np.isfinite(b_nan_att)), "NaN roll/pitch blinded 1.5 m wall!")
        self.assertEqual(len([x for x in w if issubclass(x.category, RuntimeWarning)]), 0)
        # lidar_bins with NaN angles must NOT write a ghost obstacle into bin 0!
        ang = np.array([np.nan, np.inf, -np.inf, 0.0])
        rng = np.array([0.4, 0.5, 0.6, 3.0])
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter("always", RuntimeWarning)
            lb = rp.lidar_bins(ang, rng)
        self.assertTrue(np.isinf(lb[0]), "NaN angle wrote ghost obstacle into bin 0: %s" % lb[0])
        self.assertEqual(len([x for x in w2 if issubclass(x.category, RuntimeWarning)]), 0)

    def test_safety_shield_nan_vel_negative_vmax_and_bad_bins(self):
        import rl_policy_np as rp
        sh = rp.SafetyShield(hard_standoff=1.0, brake_gain=0.8, repulse_speed=0.25)
        lb_close = np.full(rp.N_LIDAR, np.inf)
        lb_close[16] = 0.7  # obstacle directly ahead inside hard_standoff
        # 1) NaN commanded vel MUST NOT bypass shield or return NaN!
        vh, nr, rm, act = sh.filter_vel([np.nan, 0.0], None, lb_close, vmax=1.0)
        self.assertTrue(np.all(np.isfinite(vh)), "SafetyShield returned NaN vel: %s" % vh)
        self.assertTrue(act)
        self.assertLess(float(vh[0]), -0.1, "SafetyShield failed to repulse on NaN input vel")
        # 2) Negative vmax MUST NOT reverse repulsion INTO obstacle!
        vh_neg, _, _, _ = sh.filter_vel([0.5, 0.0], None, lb_close, vmax=-1.0)
        self.assertTrue(np.all(np.isfinite(vh_neg)))
        self.assertLessEqual(float(vh_neg[0]), 0.0)
        # 3) Negative range sentinel must NOT trigger false emergency repulsion
        lb_neg = np.full(rp.N_LIDAR, np.inf)
        lb_neg[16] = -1.0
        vh_ok, nr_ok, _, act_ok = sh.filter_vel([0.8, 0.0], None, lb_neg, vmax=1.0)
        self.assertFalse(act_ok, "Negative range sentinel falsely triggered repulsion")
        self.assertAlmostEqual(float(vh_ok[0]), 0.8, places=4)
        # 4) Wrong-length depth/lidar bin arrays must not raise broadcast ValueError
        vh_bad, _, _, _ = sh.filter_vel([0.5, 0.0], np.ones(10), np.ones(5), vmax=1.0)
        self.assertTrue(np.all(np.isfinite(vh_bad)))

    def test_general_nav_controller_pitch_sign_nan_hold_and_short_bins(self):
        import rl_policy_np as rp
        # Build a policy whose output directly echoes obs[3] (pitch / 0.5) so we verify pitch sign!
        W0 = np.zeros((2, rp.OBS_DIM), np.float32)
        W0[0, 3] = 1.0  # linear copy of obs[3] = pitch / 0.5
        W1 = np.array([[1.0, 0.0], [0.0, 0.0]], np.float32)
        b0 = np.zeros(2, np.float32)
        b1 = np.zeros(2, np.float32)
        p_echo = os.path.join(self.td, "echo_pitch.npz")
        _make_dummy_policy_npz(p_echo, W0=W0, b0=b0, W1=W1, b1=b1)
        ctl = rp.GeneralNavController(p_echo, [(5.0, 0.0)], vmax=1.0, use_shield=False)
        bins72 = np.full(72, 65535, dtype=np.int32)
        # PX4 FRD nose-up pitch = +0.2 rad -> build_obs expects nose-up positive (+0.2 / 0.5 = +0.4) -> tanh(+0.4) > 0!
        out_p = ctl.step_exec({
            "pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "roll": 0.0, "pitch": 0.2, "h": 1.05, "bins": bins72, "fresh": True,
        })
        self.assertEqual(out_p["mode"], "vel_ned")
        self.assertGreater(out_p["vn"], 0.30, "GeneralNavController inverted nose-up FRD pitch sign (got vn=%.3f)!" % out_p["vn"])

        # NaN pos/vel/yaw/h MUST trigger mode="hold" with 0.0 velocities, NOT vel_ned with NaN!
        for bad_obs in (
            {"pos_ned": (np.nan, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0), "yaw": 0.0, "h": 1.05, "fresh": True},
            {"pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, np.inf, 0.0), "yaw": 0.0, "h": 1.05, "fresh": True},
            {"pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0), "yaw": np.nan, "h": 1.05, "fresh": True},
            {"pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0), "yaw": 0.0, "h": np.nan, "fresh": True},
        ):
            res = ctl.step_exec(bad_obs)
            self.assertEqual(res["mode"], "hold", "Non-finite obs did not hold: %s" % res)
            self.assertTrue(res["request_hold"])
            for k in ("vn", "ve", "vd", "yaw_rate"):
                self.assertTrue(math.isfinite(res[k]))
        # Short bins (< 72) must NOT crash with IndexError
        out_short = ctl.step_exec({
            "pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "bins": np.full(10, 200, dtype=np.int32), "fresh": True,
        })
        self.assertEqual(out_short["mode"], "vel_ned")
        self.assertTrue(math.isfinite(out_short["vn"]) and math.isfinite(out_short["ve"]))

    def test_rl_mem01_low_table_depth_memory_hfov_vfov_ttl_cap_and_clock_jump(self):
        """Regression for RL-MEM-01 [P0] caught in live Gazebo low_table_slalom (#187/#188):
        0.65 m sub-lidar tables disappear both outside forward +-35 deg D430 horizontal FOV
        (2D overhead lidar reports 801 cm clear) and inside close-range vertical-FOV blind zone
        (< ~1.3 m). Bounded local world-NED depth memory must preserve them without false erasure,
        pin close cells across > 10 s hesitations, clear past-seen cells >= 2.2 m, bound <= 128
        cells, survive backward clock jumps, and prevent closed-loop low-table contact."""
        import rl_policy_np as rp

        mem = rp.DepthObstacleMemory(ttl_s=10.0, max_cells=128, res_m=0.20, max_range_m=3.5)
        # 1) Stamp a 0.65 m low table 1.80 m ahead (world NED = (1.80, 0.0)) while facing North
        b_seen = np.full(72, 801.0, dtype=np.float32)
        b_seen[0] = 180.0
        b_seen[1] = 182.0
        b_seen[71] = 182.0
        fused1 = mem.update_bins72(10.0, 0.0, 0.0, 0.0, 1.05, b_seen)
        self.assertGreaterEqual(mem.count, 1)
        self.assertLessEqual(float(fused1[0]), 185.0)

        # 2) Horizontal FOV exit: rotate +90 deg East so table at (1.80, 0.0) is now at -90 deg
        #    (bin 54 = LEFT), where overhead 2D lidar reports 801 cm clear -> MUST NOT erase!
        b_clear = np.full(72, 801.0, dtype=np.float32)
        fused_side = mem.update_bins72(12.0, 0.0, 0.0, math.pi / 2.0, 1.05, b_clear)
        self.assertGreaterEqual(mem.count, 1)
        self.assertLessEqual(float(fused_side[54]), 190.0,
                             "Side 2D lidar erased remembered low table (bin54=%.1f cm)!" % fused_side[54])

        # 3) Vertical-FOV close blind zone: drone moves to (0.95, 0.0) facing North (0.85 m from table)
        #    where live D430 shoots OVER the 0.65 m table and reads 601 cm clear -> MUST NOT erase!
        #    Also verify proximity pinning: even after 15 s (> 10 s TTL) hovering at 0.85 m, table persists!
        b_vfov_blind = np.full(72, 601.0, dtype=np.float32)
        fused_close = mem.update_bins72(25.0, 0.95, 0.0, 0.0, 1.05, b_vfov_blind)
        self.assertGreaterEqual(mem.count, 1, "Close blind-zone table expired while drone was 0.85 m away!")
        self.assertLessEqual(float(fused_close[0]), 95.0,
                             "Vertical-FOV blind-zone clear ray erased close table (bin0=%.1f cm)!" % fused_close[0])

        # 4) Backward clock jump (-20 s) must rebase timestamps cleanly (not freeze or expire)
        fused_jmp = mem.update_bins72(5.0, 0.95, 0.0, 0.0, 1.05, b_vfov_blind)
        self.assertGreaterEqual(mem.count, 1)
        self.assertLessEqual(float(fused_jmp[0]), 95.0)

        # 5) Safe forward-depth clearing beyond vertical-FOV safe distance (>= 2.2 m):
        #    drone backs up to (-0.80, 0.0) (2.60 m from table) and forward depth sees clear 601 cm -> clears!
        mem.update_bins72(6.0, -0.80, 0.0, 0.0, 1.05, b_vfov_blind)
        self.assertEqual(mem.count, 0, "Forward depth clear ray at 2.60 m failed to clear removed obstacle!")

        # 6) TTL expiration once far (>= 2.2 m) and unseen: stamp at (1.5, 0.0), move to (-2.0, 0.0)
        #    looking away (yaw=pi), verify expires after > 10 s
        mem.update_bins72(10.0, 0.0, 0.0, 0.0, 1.05, b_seen)
        self.assertGreaterEqual(mem.count, 1)
        mem.update_bins72(21.0, -2.0, 0.0, math.pi, 1.05, b_clear)
        self.assertEqual(mem.count, 0, "Far unseen cell failed to expire after TTL!")

        # 7) Bounded <= 128 cells cap under 250 distinct cells, evicting farthest and keeping nearest
        for i in range(250):
            b_hit = np.full(72, 801.0, dtype=np.float32)
            b_hit[0] = 150.0
            mem.update_bins72(30.0 + i * 0.01, float(i) * 0.25, 0.0, 0.0, 1.05, b_hit)
            self.assertLessEqual(mem.count, 128)
        # Nearest cell to final drone pos (62.25 + 1.5 = 63.75) must be retained
        fused_cap = mem.project_bins72_cm(62.25, 0.0, 0.0)
        self.assertLessEqual(float(fused_cap[0]), 165.0)

        # 7b) ObstacleFilter release-ramp rejection: receding bins (+15 cm/tick = +300 cm/s)
        #     must NOT paint phantom world-NED trails behind passed pillars!
        mem_rf = rp.DepthObstacleMemory(ttl_s=10.0, max_cells=128)
        b_ramp0 = np.full(72, 801.0, dtype=np.float32)
        b_ramp0[0] = 180.0
        mem_rf.update_bins72(1.0, 0.0, 0.0, 0.0, 1.05, b_ramp0)
        c_before = mem_rf.count
        b_ramp1 = np.full(72, 801.0, dtype=np.float32)
        b_ramp1[0] = 240.0  # +60 cm jump on release ramp -> MUST be ignored!
        mem_rf.update_bins72(1.05, 0.05, 0.0, 0.0, 1.05, b_ramp1)
        self.assertEqual(mem_rf.count, c_before, "ObstacleFilter release-ramp tail stamped a phantom cell!")

        # 8) Explicit obs["depth_bins"] path through GeneralNavController + SafetyShield:
        #    Policy always commands +1.0 forward; drone sees low table at 1.50 m, then enters
        #    0.80 m vertical-FOV blind zone (live depth=inf, lidar=inf) -> SafetyShield MUST repel!
        W0 = np.zeros((2, rp.OBS_DIM), np.float32)
        b0 = np.array([2.0, 0.0], np.float32)
        W1 = np.array([[1.0, 0.0], [0.0, 0.0]], np.float32)
        b1 = np.zeros(2, np.float32)
        p_fwd = os.path.join(self.td, "always_fwd.npz")
        _make_dummy_policy_npz(p_fwd, W0=W0, b0=b0, W1=W1, b1=b1)
        ctl_nomem = rp.GeneralNavController(p_fwd, [(5.0, 0.0)], vmax=0.85, use_shield=True, use_depth_mem=False)
        ctl_mem = rp.GeneralNavController(p_fwd, [(5.0, 0.0)], vmax=0.85, use_shield=True, use_depth_mem=True)
        d_hit = np.full(rp.N_DEPTH, np.inf, dtype=np.float32)
        d_hit[14:18] = 1.50  # straight ahead
        d_clear = np.full(rp.N_DEPTH, np.inf, dtype=np.float32)
        l_clear = np.full(rp.N_LIDAR, np.inf, dtype=np.float32)
        # Tick 1 at (0, 0): both see table at 1.50 m
        for c in (ctl_nomem, ctl_mem):
            c.step_exec({"t": 1.0, "pos_ned": (0.0, 0.0, -0.85), "vel_ned": (0.5, 0.0, 0.0),
                         "yaw": 0.0, "h": 1.05, "depth_bins": d_hit, "lidar_bins": l_clear, "fresh": True})
        # Tick 2 at (0.75, 0.0): 0.75 m from table, inside vFOV blind zone (live sensors all clear!)
        act_nomem = ctl_nomem.step_exec({"t": 2.0, "pos_ned": (0.75, 0.0, -0.85), "vel_ned": (0.5, 0.0, 0.0),
                                         "yaw": 0.0, "h": 1.05, "depth_bins": d_clear, "lidar_bins": l_clear, "fresh": True})
        act_mem = ctl_mem.step_exec({"t": 2.0, "pos_ned": (0.75, 0.0, -0.85), "vel_ned": (0.5, 0.0, 0.0),
                                     "yaw": 0.0, "h": 1.05, "depth_bins": d_clear, "lidar_bins": l_clear, "fresh": True})
        # Without memory, drone blindly charges straight into table (vn > +0.5 m/s)
        self.assertGreater(act_nomem["vn"], 0.50)
        # With RL-MEM-01 memory, SafetyShield detects remembered table at 0.75 m < 0.92 m and repels!
        self.assertTrue(act_mem["meta"]["shield_active"])
        self.assertLess(act_mem["vn"], -0.05, "RL-MEM-01 failed to repel from blind-zone table (vn=%.3f)!" % act_mem["vn"])
        self.assertGreater(act_mem["meta"]["mem_cells"], 0)

    def test_real_policy_latency_and_fuzz(self):
        import rl_policy_np as rp
        real_pol = os.path.join(REPO, "rl/general_nav_policy.npz")
        if not os.path.isfile(real_pol):
            self.skipTest("rl/general_nav_policy.npz not present")
        pol = rp.Policy(real_pol)
        rng = np.random.RandomState(42)
        obs = rng.uniform(-2.0, 2.0, (500, rp.OBS_DIM)).astype(np.float32)
        obs[10, 5] = np.nan
        obs[20, 17] = np.inf
        ts = []
        for i in range(500):
            t0 = time.perf_counter()
            a = pol(obs[i])
            ts.append((time.perf_counter() - t0) * 1e3)
            self.assertTrue(np.all(np.isfinite(a)))
            self.assertTrue(np.all(np.abs(a) <= 1.0))
        self.assertLess(float(np.median(ts)), 2.0, "Policy median inference too slow: %.3f ms" % np.median(ts))


class TestRLShadowAdversarial(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="rl_shadow_adv_")
        self.pol_path = os.path.join(self.td, "pol.npz")
        _make_dummy_policy_npz(self.pol_path)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_px4_quat_to_nwu_euler_exact_pitch_sign_and_degenerate_quat(self):
        import rl_shadow as rs
        # Physical attitude: yaw_ccw=+30 deg, pitch_nose_up=+15 deg, roll_right_down=+10 deg
        yaw_ccw = math.radians(30.0)
        pitch_up = math.radians(15.0)
        roll_rd = math.radians(10.0)
        R_frd_ned = Rot.from_euler("ZYX", [-yaw_ccw, pitch_up, roll_rd]).as_matrix()
        qx, qy, qz, qw = Rot.from_matrix(R_frd_ned).as_quat()
        r, p, y = rs.px4_quat_to_nwu_euler(qw, qx, qy, qz)
        self.assertAlmostEqual(r, roll_rd, places=6)
        self.assertAlmostEqual(p, pitch_up, places=6, msg="PX4 nose-up pitch sign inverted!")
        self.assertAlmostEqual(y, yaw_ccw, places=6)
        # Unnormalized quaternion (2x scale) must still produce exact angles
        r2, p2, y2 = rs.px4_quat_to_nwu_euler(2 * qw, 2 * qx, 2 * qy, 2 * qz)
        self.assertAlmostEqual(p2, pitch_up, places=6)
        # Zero or NaN quaternion returns None instead of NaN/garbage
        self.assertIsNone(rs.px4_quat_to_nwu_euler(0.0, 0.0, 0.0, 0.0))
        self.assertIsNone(rs.px4_quat_to_nwu_euler(float("nan"), 0.0, 0.0, 1.0))

    def test_vel_3pt_duplicate_and_backward_timestamps(self):
        import rl_shadow as rs
        p1, p2, p3 = np.array([0.0, 0.0, 1.0]), np.array([0.1, 0.0, 1.0]), np.array([0.2, 0.0, 1.0])
        # Valid constant velocity 1.0 m/s
        v = rs.vel_3pt((1.0, p1), (1.1, p2), (1.2, p3))
        self.assertIsNotNone(v)
        np.testing.assert_allclose(v, [1.0, 0.0, 0.0], atol=1e-6)
        # Duplicate t1==t2 or t2==t3 MUST return None, NOT ZeroDivisionError!
        self.assertIsNone(rs.vel_3pt((1.0, p1), (1.0, p2), (1.1, p3)))
        self.assertIsNone(rs.vel_3pt((1.0, p1), (1.1, p2), (1.1, p3)))
        # Backward clock jump t2 < t1 while t3 > t1 MUST return None!
        self.assertIsNone(rs.vel_3pt((10.0, p1), (9.0, p2), (10.1, p3)))
        # NaN pose MUST return None!
        self.assertIsNone(rs.vel_3pt((1.0, p1), (1.1, np.array([np.nan, 0.0, 1.0])), (1.2, p3)))

    def test_parse_goals_and_bench_small_n(self):
        import rl_shadow as rs
        with self.assertRaises(ValueError):
            rs.parse_goals([])
        with self.assertRaises(ValueError):
            rs.parse_goals(["1,0,plane:0:0:1.0", "3,0"])
        # bench with -n 10 (< 50) must NOT raise IndexError
        out = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = out
            rs.bench(types.SimpleNamespace(policy=self.pol_path, n=10))
        finally:
            sys.stdout = old_stdout
        self.assertIn("forward pass median", out.getvalue())

    def test_async_csv_writer_nonblocking_bounded_and_closes_cleanly(self):
        import rl_shadow as rs
        csv_p = os.path.join(self.td, "shadow.csv")
        w = rs._AsyncCsvWriter(csv_p, "a,b\n", maxsize=8)
        for i in range(20):
            w.write("%d,%d\n" % (i, i * 2))
        w.close()
        with open(csv_p) as fp:
            lines = fp.read().splitlines()
        self.assertEqual(lines[0], "a,b")
        self.assertGreaterEqual(len(lines), 2)

    def test_shadow_core_backward_clock_jump_and_nan_immunity(self):
        import rl_policy_np as rp
        import rl_shadow as rs
        pol = rp.Policy(self.pol_path)
        db = rp.DepthBins(385.0, 385.0, 320.0, 240.0, 640, 480, step=4)
        csv_p = os.path.join(self.td, "run.csv")
        # Run with a fake monotonic clock and a wall clock that jumps backward by 500,000 s
        wall = [1700000000.0]
        mono = [100.0]
        core = rs.ShadowCore(
            pol, db, rs.parse_goals(["3,0"]), vmax=1.0, use_lidar=True, use_px4=False,
            lidar_rmin=0.1, hagl=1.0, log_path=csv_p,
            wall_clock=lambda: wall[0], mono_clock=lambda: mono[0],
        )
        try:
            # Feed a scan at mono=100.0, wall=1.7e9
            core.on_scan_arrays(np.linspace(-math.pi, math.pi, 36), np.full(36, 2.0))
            # Feed 3 valid poses
            for k in range(3):
                mono[0] = 100.1 + 0.1 * k
                core.on_vio_pose(10.0 + 0.1 * k, [0.1 * k, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0])
            # Now jump WALL clock backward by 500,000 s while MONO advances by 2.0 s (> 0.5 s lidar stale!)
            wall[0] -= 500000.0
            mono[0] += 2.0
            z = np.full((480, 640), 2.5, np.float32)
            res = core.step_depth(z, stamp=10.3)
            self.assertIsNotNone(res)
            # Stale lidar scan MUST be detected via monotonic clock -> lidar_min = inf (NOT 2.0 m!)
            self.assertTrue(math.isinf(res["lidar_min"]), "Wall-clock backward jump fooled lidar staleness!")
            self.assertGreaterEqual(res["pose_age_ms"], 1900.0, "pose_age_ms corrupted by wall-clock jump!")
            # Now inject a NaN VIO pose + backward timestamp pose -> must NOT poison act or crash!
            core.on_vio_pose(10.4, [float("nan"), 0.0, 1.0], [0.0, 0.0, 0.0, 1.0])
            core.on_vio_pose(5.0, [0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0])  # backward jump resets pose window
            res_after_jump = core.step_depth(z, stamp=5.0)
            self.assertIsNone(res_after_jump)  # waiting for 3 fresh monotonic poses
            for k in range(1, 4):
                mono[0] += 0.1
                core.on_vio_pose(5.0 + 0.1 * k, [0.1 * k, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0])
            res_rec = core.step_depth(z, stamp=5.3)
            self.assertIsNotNone(res_rec, "Did not recover after backward VIO timestamp jump!")
            self.assertTrue(np.all(np.isfinite(res_rec["vh"])))
        finally:
            core.close()

    def test_rl_shadow_mock_rclpy_zero_publishers_and_corrupt_cdr_resilience(self):
        """Runtime check: both VIO and --px4 modes register ONLY subscriptions (zero publishers)
        and survive truncated/corrupt CDR payloads without crashing rclpy.spin."""
        import rl_shadow as rs
        for mode_flags in ([], ["--px4", "--lidar"]):
            subs = []
            pubs = []

            class _FakeNode:
                def create_subscription(self, msg_t, topic, cb, qos, raw=False):
                    subs.append((topic, cb, raw))

                def create_publisher(self, *args, **kwargs):
                    pubs.append((args, kwargs))
                    raise AssertionError("rl_shadow MUST NEVER create a publisher!")

                def destroy_node(self):
                    pass

            fake_rclpy = types.ModuleType("rclpy")
            fake_rclpy.init = lambda *a, **k: None
            fake_rclpy.create_node = lambda name: _FakeNode()

            def _fake_spin(node):
                # Fuzz every raw subscription callback with truncated/garbage CDR bytes
                for topic, cb, is_raw in subs:
                    if is_raw:
                        cb(b"")
                        cb(b"\x00\x01\x00\x00\xff\xff")
                        cb(b"\x00\x00\x00\x00" + b"\x00" * 64)

            fake_rclpy.spin = _fake_spin
            fake_qos = types.ModuleType("rclpy.qos")
            fake_qos.DurabilityPolicy = types.SimpleNamespace(TRANSIENT_LOCAL=1)
            fake_qos.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
            fake_qos.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1)
            fake_qos.QoSProfile = lambda **kw: kw
            fake_qos.qos_profile_sensor_data = {}

            fake_geo = types.ModuleType("geometry_msgs.msg")
            fake_geo.PoseWithCovarianceStamped = object
            fake_sen = types.ModuleType("sensor_msgs.msg")
            fake_sen.Image = object
            fake_sen.LaserScan = object
            fake_px4 = types.ModuleType("px4_msgs.msg")
            fake_px4.VehicleAttitude = object
            fake_px4.VehicleLocalPosition = object

            class _FakeParser:
                def __init__(self, cls):
                    pass

                def unpack(self, raw):
                    raise ValueError("truncated CDR")

            fake_cdr = types.ModuleType("px4_cdr")
            fake_cdr.AttitudeParser = _FakeParser
            fake_cdr.LocalPositionParser = _FakeParser

            injected = {
                "rclpy": fake_rclpy, "rclpy.qos": fake_qos,
                "geometry_msgs": types.ModuleType("geometry_msgs"), "geometry_msgs.msg": fake_geo,
                "sensor_msgs": types.ModuleType("sensor_msgs"), "sensor_msgs.msg": fake_sen,
                "px4_msgs": types.ModuleType("px4_msgs"), "px4_msgs.msg": fake_px4,
                "px4_cdr": fake_cdr,
            }
            saved = {k: sys.modules.get(k) for k in injected}
            old_argv = sys.argv
            try:
                sys.modules.update(injected)
                sys.argv = ["rl_shadow.py", "--policy", self.pol_path, "--log", self.td] + mode_flags
                rs.main()
            finally:
                sys.argv = old_argv
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v
            self.assertEqual(len(pubs), 0, "Publisher created in mode %s!" % mode_flags)
            self.assertGreaterEqual(len(subs), 2)
            for topic, _, _ in subs:
                self.assertFalse(topic.startswith("/fmu/in/"), "Subscribed to /fmu/in topic %s" % topic)


class TestLoopCloseFuseAndLcAdversarial(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="lc_adv_")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def _fuser_args(self):
        return types.SimpleNamespace(
            sigma_p=0.3, sigma_yaw=2.0, q_p=0.3, q_yaw=0.3, q_gap=0.4,
            gap_cap=8.0, gate=18.47, reset=5, init=3, ref_inl=80,
            latency=0.7, twin=None, twin_scale=1.5, twin_latency=0.4,
            twin_policy="always", twin_after=3.0, twin_only=False,
            wfb_down="", holdout=False, outage=0.0, rate=1.5, z_rate=0.3,
            yaw_rate=3.0, jump=1.0, td=0.0,
        )

    def test_fuser_yaw_wrap_outlier_median_and_empty_batch(self):
        import fuse
        fu = fuse.Fuser(self._fuser_args())
        with self.assertRaises(ValueError):
            fu.init(1.0, [])
        # Circular median across +-pi with an outlier FIRST fix (0.0 vs +3.0 and -3.0 rad)
        I3 = np.eye(3)
        batch = [
            (np.zeros(3), I3, np.zeros(3), fuse.rz(0.0), 100),     # outlier first fix!
            (np.zeros(3), I3, np.zeros(3), fuse.rz(3.05), 100),    # near +pi
            (np.zeros(3), I3, np.zeros(3), fuse.rz(-3.05), 100),   # near -pi
        ]
        fu.init(1.0, batch)
        # True consensus yaw is near +-pi (|dy| > 2.9 rad), NOT 0.0, and MUST be wrapped in [-pi, pi]
        self.assertGreater(abs(fu.x[3]), 2.9, "Outlier first fix hijacked circular median: dy=%.3f" % fu.x[3])
        self.assertLessEqual(abs(fu.x[3]), math.pi + 1e-9, "init yaw not wrapped: dy=%.3f" % fu.x[3])

    def test_fuser_joseph_psd_nan_rejection_singular_and_backward_dt(self):
        import fuse
        fu = fuse.Fuser(self._fuser_args())
        I3 = np.eye(3)
        fu.init(10.0, [(np.zeros(3), I3, np.zeros(3), I3, 100)] * 3)
        # 1) Large lever arm (200 m) + 200 tight updates: P MUST remain symmetric & PSD
        for k in range(1, 201):
            pv = np.array([200.0, 50.0, 0.0])
            ok = fu.update(10.0 + k * 0.5, pv, I3, pv, I3, 500)
            self.assertTrue(ok)
            eigs = np.linalg.eigvalsh(0.5 * (fu.P + fu.P.T))
            self.assertGreater(float(eigs.min()), -1e-10, "Covariance lost PSD: min eig=%g" % eigs.min())
            self.assertLess(float(np.max(np.abs(fu.P - fu.P.T))), 1e-10, "Covariance lost symmetry!")
        # 2) NaN fix MUST be rejected and MUST NOT poison state x or P!
        x_good = fu.x.copy()
        P_good = fu.P.copy()
        res_nan = fu.update(111.0, np.array([np.nan, 0.0, 0.0]), I3, np.zeros(3), I3, 100)
        self.assertFalse(res_nan, "NaN fix passed Mahalanobis gate!")
        np.testing.assert_allclose(fu.x, x_good)
        self.assertTrue(np.all(np.isfinite(fu.P)))
        # 3) Backward timestamp jump MUST NOT rewind fu.t or break hist_t ordering!
        t_before = fu.t
        fu.predict(t_before - 50.0)
        self.assertEqual(fu.t, t_before, "predict() rewound self.t backward!")
        res_back = fu.update(t_before - 10.0, np.zeros(3), I3, np.zeros(3), I3, 100)
        self.assertFalse(res_back, "Out-of-order backward fix should be rejected!")
        self.assertTrue(all(fu.hist_t[i] <= fu.hist_t[i + 1] for i in range(len(fu.hist_t) - 1)))
        # 4) Singular / zero P + zero scale must NOT crash with LinAlgError!
        fu.P = np.zeros((4, 4))
        ok_sing = fu.update(t_before + 0.0, np.zeros(3), I3, np.zeros(3), I3, 100, scale=0.0)
        self.assertIsInstance(ok_sing, bool)
        self.assertTrue(np.all(np.isfinite(fu.x)) and np.all(np.isfinite(fu.P)))
        # 5) Optional max_hist cap prevents unbounded history growth
        fu_cap = fuse.Fuser(self._fuser_args(), max_hist=10)
        fu_cap.init(0.0, [(np.zeros(3), I3, np.zeros(3), I3, 100)])
        for k in range(1, 50):
            fu_cap.update(float(k), np.zeros(3), I3, np.zeros(3), I3, 100)
        self.assertLessEqual(len(fu_cap.hist), 10)

    def test_fuse_load_fixes_and_run_one_empty_and_no_resource_warning(self):
        import fuse
        import lc
        run_empty = os.path.join(self.td, "run_empty")
        os.makedirs(run_empty)
        with open(os.path.join(run_empty, "frames.txt"), "w") as fp:
            fp.write("# empty\n1.0 0 0 0 0 0 0 0 1\n2.0 2 1 2 3 0 0 0 0\n")  # 1 unfixed + 1 zero-norm quat!
        with open(os.path.join(run_empty, "matches.txt"), "w") as fp:
            fp.write("# empty\n")
        tf, pf, Rf, nf = fuse.load_fixes(run_empty)
        self.assertEqual(len(tf), 0)
        self.assertEqual(Rf.shape, (0, 3, 3))
        # run_one with 0 valid fixes must return graceful message, NOT crash tf.min()
        est = (np.array([1.0, 2.0]), Rot.from_quat([[0, 0, 0, 1], [0, 0, 0, 1]]), np.zeros((2, 3)))
        cal = {"T_i_c0": np.eye(4)}
        msg, out = fuse.run_one(self._fuser_args(), run_empty, est, cal)
        self.assertIsNone(out)
        self.assertIn("no fusion", msg)

    def test_lc_pose_at_nn_match_triangulate_and_vio_prior_adversarial(self):
        import lc
        # 1) load_est + pose_at on 1-row, duplicate timestamps, and backward timestamps
        est_p = os.path.join(self.td, "est.txt")
        with open(est_p, "w") as fp:
            fp.write("10.0 0 0 0 1 1 2 3\n")
        est1 = lc.load_est(est_p)
        T1 = lc.pose_at(est1, 10.5)
        np.testing.assert_allclose(T1[:3, 3], [1, 2, 3])
        with open(est_p, "w") as fp:
            fp.write("10.0 0 0 0 1 0 0 0\n10.0 0 0 0 1 0 0 0\n9.5 0 0 0 1 9 9 9\n11.0 0 0 0 1 1 0 0\n")
        est_dup = lc.load_est(est_p)
        T_mid = lc.pose_at(est_dup, 10.5)
        self.assertTrue(np.all(np.isfinite(T_mid)))
        self.assertAlmostEqual(float(T_mid[0, 3]), 0.5, places=5)

        # 2) nn_match on empty (0, 256) and NaN descriptors
        m_empty = lc.nn_match(np.zeros((0, 256), np.float32), np.ones((5, 256), np.float32), 0.75)
        self.assertEqual(m_empty.shape, (0, 2))
        d0 = np.array([[1.0, 0.0], [np.nan, np.nan]], np.float32)
        d1 = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
        m_nan = lc.nn_match(d0, d1, 0.75)
        self.assertEqual(m_nan.tolist(), [[0, 0]])

        # 3) triangulate on empty and parallel rays (X[3]==0)
        cal = {
            "K0": np.array([[385.0, 0, 320.0], [0, 385.0, 240.0], [0, 0, 1.0]]),
            "D0": np.zeros(4),
            "K1": np.array([[385.0, 0, 320.0], [0, 385.0, 240.0], [0, 0, 1.0]]),
            "D1": np.zeros(4),
            "T_c1_c0": np.array([[1, 0, 0, -0.05], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]),
            "T_i_c0": np.eye(4),
        }
        X0, ok0 = lc.triangulate(cal, np.zeros((0, 2)), np.zeros((0, 2)))
        self.assertEqual(X0.shape, (0, 3))
        self.assertEqual(len(ok0), 0)
        # Identical pixel coords in left/right -> parallel rays -> zero disparity -> must not warn/crash!
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            Xp, okp = lc.triangulate(cal, np.array([[320.0, 240.0]]), np.array([[320.0, 240.0]]))
        self.assertFalse(bool(okp[0]))
        self.assertEqual(len([x for x in w if issubclass(x.category, RuntimeWarning)]), 0)

        # 4) VioPrior: NaN rejection, +-pi outlier median, out-of-order timestamp, bounded memory
        est_long = (
            np.linspace(0.0, 5000.0, 501),
            Rot.from_quat(np.tile([0.0, 0.0, 0.0, 1.0], (501, 1))),
            np.zeros((501, 3)),
        )
        vp = lc.VioPrior(est_long, cal, td=0.0, win=20.0, nmin=3, r=1.5, grow=0.1, k=2)
        vp.add(1.0, [np.nan, 0.0, 0.0], np.eye(3))
        self.assertEqual(len(vp.fixes), 0, "VioPrior accepted NaN fix!")
        vp.add(1.0, [0.0, 0.0, 0.0], lc.rz(0.0))    # outlier first
        vp.add(2.0, [0.0, 0.0, 0.0], lc.rz(3.05))
        vp.add(3.0, [0.0, 0.0, 0.0], lc.rz(-3.05))
        pred = vp.predict(4.0)
        self.assertIsNotNone(pred)
        self.assertTrue(np.all(np.isfinite(pred["p"])))
        # Out-of-order earlier fix must not corrupt age (r must use max timestamp in window)
        vp.add(1.5, [0.0, 0.0, 0.0], lc.rz(3.05))
        pred2 = vp.predict(4.0)
        self.assertAlmostEqual(pred2["r"], 1.5 + 0.1 * (4.0 - 3.0), places=5)
        # 2000 sequential fixes -> pruned to window (bounded memory!)
        for k in range(10, 2010):
            vp.add(float(k), [0.0, 0.0, 0.0], np.eye(3))
        self.assertLessEqual(len(vp.fixes), 60, "VioPrior.fixes grew unbounded (%d)!" % len(vp.fixes))

    def test_lc_load_map_and_close_space_path_no_resource_warning(self):
        import lc
        map_dir = os.path.join(self.td, "map with space")
        run_dir = os.path.join(self.td, "run with space")
        out_dir = os.path.join(self.td, "out with space")
        os.makedirs(map_dir)
        os.makedirs(run_dir)
        for i in range(3):
            T = np.eye(4)
            T[0, 3] = float(i)
            np.savez(os.path.join(map_dir, "kf_%05d.npz" % i), ns=int((i + 1) * 1e9), T_w_c=T)
        np.save(os.path.join(map_dir, "gdesc.npy"), np.zeros((3, 4), np.float32))
        with open(os.path.join(map_dir, "kfs.txt"), "w") as fp:
            fp.write("# ns n3d nkp\n")
        kal_p = os.path.join(self.td, "kal.yaml")
        with open(kal_p, "w") as fp:
            fp.write(
                "cam0:\n  intrinsics: [385, 385, 320, 240]\n  distortion_coeffs: [0,0,0,0]\n"
                "  T_cam_imu: [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]\n"
                "cam1:\n  intrinsics: [385, 385, 320, 240]\n  distortion_coeffs: [0,0,0,0]\n"
                "  T_cam_imu: [[1,0,0,-0.05],[0,1,0,0],[0,0,1,0],[0,0,0,1]]\n"
            )
        with open(os.path.join(map_dir, "map.json"), "w") as fp:
            json.dump({"td": 0.0, "kalibr_path": kal_p}, fp)
        est_p = os.path.join(self.td, "est.txt")
        with open(est_p, "w") as fp:
            for i in range(3):
                fp.write("%.3f 0 0 0 1 %.3f 0 0\n" % (float(i + 1), float(i)))
        # Include an out-of-bounds best_kf=99 and zero-norm quat to verify resilience
        with open(os.path.join(run_dir, "frames.txt"), "w") as fp:
            fp.write("3.0 2 0.0 0.0 0.0 0 0 0 1\n2.0 2 0.0 0.0 0.0 0 0 0 0\n")
        with open(os.path.join(run_dir, "matches.txt"), "w") as fp:
            fp.write("3.0 G:0 99 50 2 0.1\n2.0 G:0 0 50 2 0.1\n")
        # load_map + cmd_close must emit 0 ResourceWarnings and copy map files into space-containing path
        kfs, G = lc.load_map(map_dir)
        self.assertEqual(len(kfs), 3)
        lc.cmd_close(types.SimpleNamespace(map=map_dir, run=run_dir, est=est_p, out=out_dir, td=0.0, gate=5.0, kalibr=None))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "est.txt")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "map", "map.json")))


class TestFlightReportsMetricsAndEscModelAdversarial(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="rep_adv_")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_all_11_real_flight_logs_report_and_metrics(self):
        import flight_report as fr
        import px4_log_metrics as pm
        present = [(nm, p) for nm, p in ELEVEN_LOGS if os.path.isfile(p)]
        if len(present) < 11:
            self.skipTest("Expected all 11 real logs in data_bench/fclog, found %d" % len(present))
        for nm, path in present:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", RuntimeWarning)
                rep = fr.analyze_flight(path)
                txt = fr.format_report(rep)
                # Strict RFC 8259 JSON (no NaN/Infinity!)
                raw_json = json.dumps(rep, allow_nan=False)
                self.assertTrue(len(raw_json) > 100 and len(txt) > 50)
                buf = io.StringIO()
                old_out = sys.stdout
                try:
                    sys.stdout = buf
                    pm.analyze(path)
                finally:
                    sys.stdout = old_out
                self.assertIn("===", buf.getvalue())
            rt_w = [x for x in w if issubclass(x.category, RuntimeWarning)]
            self.assertEqual(len(rt_w), 0, "%s emitted RuntimeWarning: %s" % (nm, rt_w))

            if nm == "log13":
                self.assertEqual(rep["esc"]["verdict"], "AM32_EDT_DRIFT_SUSPECT")
                self.assertTrue(rep["esc"]["edt_suspect"])
                # True p5 ratio is ~1.09x, MUST NOT be clamped down to 1.00x!
                self.assertGreater(rep["esc"]["v_ratio_range"][0], 1.05,
                                   "log13 min v_ratio clamped to 1.00: %s" % rep["esc"]["v_ratio_range"])
                self.assertGreater(rep["esc"]["v_ratio_range"][1], 1.40)
            elif nm in ("log17", "log19", "log20", "log25", "log26", "log27"):
                # Patched AM32 NO_VOLTAGE_SENSE (0.0 V): MUST NOT fabricate [1.0, 1.0] or claim valid ESC voltage!
                self.assertFalse(rep["esc"]["edt_suspect"])
                self.assertIsNone(rep["esc"]["v_ratio_range"],
                                  "%s fabricated v_ratio_range without voltage sense: %s" % (nm, rep["esc"]["v_ratio_range"]))
                self.assertNotIn("with valid ESC voltage", txt, "%s falsely claimed valid ESC voltage!" % nm)
            else:
                self.assertEqual(rep["esc"], {})

    def test_malformed_truncated_empty_ulogs_no_resource_warning(self):
        import esc_thermal_model as etm
        import flight_report as fr
        import px4_log_metrics as pm
        cases = [
            ("empty.ulg", b""),
            ("garbage.ulg", b"NOT_A_ULOG_AT_ALL_0123456789"),
            ("header_only.ulg", b"ULog\x01\x12\x35\x01" + struct.pack("<Q", 1000000)),
            ("trunc.ulg", b"ULog\x01\x12\x35\x01" + struct.pack("<Q", 1000000) + b"\x10\x00F\x00"),
        ]
        for fname, payload in cases:
            p = os.path.join(self.td, fname)
            with open(p, "wb") as fp:
                fp.write(payload)
            if fname in ("empty.ulg", "garbage.ulg"):
                with self.assertRaises(Exception):
                    fr.analyze_flight(p)
                with self.assertRaises(Exception):
                    pm.analyze(p)
                with self.assertRaises(Exception):
                    etm.simulate_flight_thermal(p)
            else:
                rep = fr.analyze_flight(p)
                txt = fr.format_report(rep)
                json.dumps(rep, allow_nan=False)
                self.assertIn("Flight Report", txt)
                buf = io.StringIO()
                old_out = sys.stdout
                try:
                    sys.stdout = buf
                    pm.analyze(p)
                finally:
                    sys.stdout = old_out
                self.assertIn("===", buf.getvalue())
                self.assertIsNone(etm.simulate_flight_thermal(p))

    def test_synthetic_nan_missing_topics_and_multiwindow_gaps(self):
        import flight_report as fr
        import px4_log_metrics as pm
        # Synthetic ULog hitting every crash path:
        # - Two airborne windows [10..30] and [90..110] (60 s landed gap between them!)
        # - EV has <= 2 airborne samples PLUS aid_src present (used to KeyError 'hz'!)
        # - actuator_motors has an all-NaN timestep + an all-NaN channel
        # - esc_status has all-NaN temperature & all-NaN rpm + empty battery_status
        # - vehicle_local_position has only 6 samples (< 25 -> used to crash px4_log_metrics np.gradient!)
        #   with duplicate timestamps (used to ZeroDivisionError!)
        # - empty vehicle_imu_status (used to IndexError [-1]!)
        t_ev = np.array([12.0, 12.1]) * 1e6
        t_obs = np.concatenate([np.linspace(11.0, 29.0, 19), np.linspace(91.0, 109.0, 19)]) * 1e6
        t_lp = np.array([11.0, 11.0, 15.0, 20.0, 95.0, 105.0]) * 1e6
        t_esc = np.array([12.0, 13.0, 14.0]) * 1e6
        fake_u = _fake_ulog(
            topics={
                ("vehicle_land_detected", 0): {
                    "timestamp": np.array([0.0, 10.0, 30.0, 90.0, 110.0]) * 1e6,
                    "landed": np.array([1, 0, 1, 0, 1]),
                },
                ("vehicle_visual_odometry", 0): {
                    "timestamp": t_ev,
                    "position[0]": np.array([0.0, np.nan]),
                    "position[1]": np.array([0.0, 0.0]),
                    "velocity[0]": np.array([np.nan, np.nan]),
                    "velocity[1]": np.array([0.0, 0.0]),
                },
                ("estimator_aid_src_ev_pos", 0): {
                    "timestamp": t_ev,
                    "innovation[0]": np.array([0.1, np.nan]),
                    "innovation[1]": np.array([0.1, np.nan]),
                    "test_ratio[0]": np.array([0.2, np.nan]),
                    "test_ratio[1]": np.array([0.2, np.nan]),
                    "fused": np.array([1, 0]),
                    "innovation_rejected": np.array([0, 1]),
                },
                ("obstacle_distance", 0): {
                    "timestamp": t_obs,
                    "min_distance": np.full(len(t_obs), 20),
                    "max_distance": np.full(len(t_obs), 800),
                    "distances[0]": np.full(len(t_obs), 150),
                },
                ("vehicle_local_position", 0): {
                    "timestamp": t_lp,
                    "vz": np.zeros(len(t_lp)),
                    "vx": np.zeros(len(t_lp)),
                    "dist_bottom": np.full(len(t_lp), 1.0),
                    "xy_reset_counter": np.array([0, 0, 0, 0, 1, 1]),  # reset happened on ground between flights!
                },
                ("distance_sensor", 0): {
                    "timestamp": np.array([11.0, 11.0, 20.0, 100.0]) * 1e6,
                    "current_distance": np.array([1.0, 1.0, 1.1, 1.0]),
                    "signal_quality": np.array([100, 100, 100, 100]),
                },
                ("actuator_motors", 0): {
                    "timestamp": np.array([15.0, 16.0, 17.0]) * 1e6,
                    "control[0]": np.array([np.nan, 0.4, 0.5]),
                    "control[1]": np.array([np.nan, 0.4, 0.5]),
                    "control[2]": np.array([np.nan, 0.4, 0.5]),
                    "control[3]": np.array([np.nan, np.nan, np.nan]),
                },
                ("esc_status", 0): {
                    "timestamp": t_esc,
                    "esc[0].esc_temperature": np.array([np.nan, np.nan, np.nan]),
                    "esc[0].esc_rpm": np.array([np.nan, np.nan, np.nan]),
                    "esc[0].esc_voltage": np.array([np.inf, np.nan, 0.0]),
                },
                ("battery_status", 0): {
                    "timestamp": np.array([]),
                    "voltage_v": np.array([]),
                    "current_a": np.array([]),
                },
                ("vehicle_imu_status", 0): {
                    "timestamp": np.array([]),
                    "accel_clipping[0]": np.array([]),
                    "accel_clipping[1]": np.array([]),
                    "accel_clipping[2]": np.array([]),
                },
                ("cpuload", 0): {
                    "timestamp": np.array([15.0, 16.0]) * 1e6,
                    "load": np.array([np.nan, 0.5]),
                    "ram_usage": np.array([np.nan, 0.3]),
                },
            },
            start_us=0, last_us=120000000,
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            rep = fr.analyze_ulog_obj(fake_u, "synth.ulg")
            rep["findings"] = fr.build_findings(rep)
            txt = fr.format_report(rep)
            json.dumps(rep, allow_nan=False)
            buf = io.StringIO()
            old_out = sys.stdout
            try:
                sys.stdout = buf
                pm.analyze_ulog_obj(fake_u, "synth.ulg")
            finally:
                sys.stdout = old_out
        rt_w = [x for x in w if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(len(rt_w), 0, "Synthetic ULog emitted RuntimeWarning: %s" % rt_w)
        # Multi-window obstacle gap MUST be ~1000 ms (within window), NOT 62,000 ms (across landed pause)!
        self.assertLess(rep["obstacles"]["max_gap_ms"], 2000.0,
                        "Multi-window hallucinated landed pause as airborne gap: %s" % rep["obstacles"])
        # Ground reset between flights MUST NOT be counted as airborne EKF reset!
        self.assertEqual(rep["ekf"]["resets"]["xy"], 0, "Ground reset counted as airborne: %s" % rep["ekf"])
        self.assertIn("Flight Report", txt)

    def test_analyze_console_bool_nan_and_clock_jump(self):
        import flight_report as fr
        cp = os.path.join(self.td, "console.jsonl")
        rows = [
            "not json",
            json.dumps({"kind": "flight", "t": True, "link": {"rtt_ms": True}, "jetson_clock_skew_s": float("nan")}),
            json.dumps({"kind": "flight", "t": 100.0, "link": {"rtt_ms": 12.0}, "jetson_clock_skew_s": 0.5,
                        "data": {"vio_px4": {"fc": {"status": {"arming_state": 2}}, "source": "lidar",
                                             "reanchors": 2, "self_map": {"builds": 1},
                                             "belly": {"why": "ok"}, "ekf_vel": [0.3, 0.0]}}}),
            json.dumps({"kind": "flight", "t": 101.0, "link": {"rtt_ms": 14.0}, "jetson_clock_skew_s": 0.5,
                        "data": {"vio_px4": {"fc": {"status": {"arming_state": 2}}, "source": "lidar"}}}),
        ]
        with open(cp, "w") as fp:
            fp.write("\n".join(rows) + "\n")
        c = fr.analyze_console(cp)
        json.dumps(c, allow_nan=False)
        self.assertAlmostEqual(c["duration_s"], 1.0, places=3)
        self.assertAlmostEqual(c["link_rtt_ms"]["p50"], 13.0, places=3)
        self.assertAlmostEqual(c["jetson_clock_skew_s"], 0.5, places=3)

    def test_esc_thermal_model_domain_eeprom_and_ode_stability(self):
        import esc_thermal_model as etm
        # 1) channel_loss domain checks
        with self.assertRaises(ValueError):
            etm.channel_loss(15.3, 5.0, 0.5, 0.0)
        with self.assertRaises(ValueError):
            etm.channel_loss(15.3, 5.0, 0.5, 24000.0, L_pp_uh=0.0)
        with self.assertRaises(ValueError):
            etm.channel_loss(float("nan"), 5.0, 0.5, 24000.0)
        # Out-of-range duty must never produce negative power dissipation!
        L_hi = etm.channel_loss(15.3, 5.0, 1.5, 24000.0, comp_pwm=False)
        self.assertGreaterEqual(L_hi["P_dead"], 0.0)
        self.assertGreaterEqual(L_hi["dI_pp"], 0.0)
        self.assertGreaterEqual(L_hi["P_act"], 0.0)
        # 2) decode & patch AM32 EEPROM validation
        with self.assertRaises(ValueError):
            etm.decode_am32_settings(b"\x00" * 10)
        with self.assertRaises(ValueError):
            etm.patch_am32_pwm_settings(b"\x00" * 10, pwm_khz=16)
        blk = bytearray(192)
        blk[etm.OFF_PWM_FREQ] = 24
        blk[etm.OFF_ADVANCE_LEVEL] = 34
        with self.assertRaises(ValueError):
            etm.patch_am32_pwm_settings(bytes(blk), comp_pwm=2)
        patched = etm.patch_am32_pwm_settings(bytes(blk), pwm_khz=16, variable_pwm=0, comp_pwm=1,
                                              advance_level=26, auto_advance=1)
        dec = etm.decode_am32_settings(patched)
        self.assertEqual(dec["pwm_frequency_khz"], 16)
        self.assertEqual(dec["advance_deg"], 15.0)
        self.assertEqual(dec["auto_advance"], 1)
        # 3) ODE stability under backward dt and huge 120 s dropout + short flight / empty m_pre
        t_ode = np.array([0.0, 1.0, 0.5, 120.5, 121.5])  # backward jump + 120 s dropout (> 2*tau=77.4s!)
        V_ode = np.array([15.3, 15.3, np.nan, 15.2, 15.1])
        I_ode = np.array([20.0, 20.0, 20.0, np.nan, 20.0])
        rpm_ode = np.array([6000.0, 6000.0, 6000.0, 6000.0, 6000.0])
        sim = etm.integrate_thermal_ode(t_ode, V_ode, I_ode, rpm_ode, f_pwm_hz=24000.0, chatter=0.026)
        self.assertTrue(np.all(np.isfinite(sim)), "ODE blew up on backward/120s dt: %s" % sim)
        self.assertTrue(np.all((sim >= 0.0) & (sim < 100.0)), "ODE unstable/negative: %s" % sim)
        # 4) Real log17/19/20 thermal validation accuracy preserved
        p17 = os.path.join(REPO, "data_bench/fclog/fc_20261216/log17_20000101_070604.ulg")
        if os.path.isfile(p17):
            res17 = etm.simulate_flight_thermal(p17)
            self.assertIsNotNone(res17)
            self.assertLess(res17["rmse_c"], 1.6)
            self.assertGreater(res17["r2"], 0.97)
        # 5) Log without esc_status (log79) returns None cleanly (no KeyError/IndexError!)
        p79 = os.path.join(REPO, "data_bench/fclog/log79_20000101_000158.ulg")
        if os.path.isfile(p79):
            self.assertIsNone(etm.simulate_flight_thermal(p79))
        # 6) lc.py CLI subparser works cleanly without Py3.7 required=True kwarg
        r_lc = subprocess.run([sys.executable, os.path.join(LOOPCLOSE_DIR, "lc.py"), "--help"],
                              capture_output=True, text=True)
        self.assertEqual(r_lc.returncode, 0, r_lc.stderr)
        self.assertIn("map", r_lc.stdout)
        # 7) Bare backup filename in run_esc_4way_action does not crash os.makedirs("")
        fake_e4_path = os.path.join(self.td, "esc_4way.py")
        with open(fake_e4_path, "w") as fp:
            fp.write(
                "import os, time\n"
                "AM32_SETTINGS_LEN = 192\n"
                "EXIT = 0\n"
                "DEVICE_READ = 1\n"
                "DEVINFO_ADDR = 0\n"
                "DEVINFO_MAGIC = b'12345678'\n"
                "AM32_MCUS = {}\n"
                "class CheckFailed(Exception): pass\n"
                "def open_serial(dev, keep_dtr=False):\n"
                "    r, w = os.pipe(); os.close(w); return r, b''\n"
                "def mavlink_heartbeat_seen(b): return False\n"
                "def init_flash(fd, ch, t): return bytes([0, 0, 0, 0])\n"
                "def fourway(fd, cmd, *a): return b''\n"
                "def firmware_name(b): return 'MOCK_AM32'\n"
                "class Esc:\n"
                "    def __init__(self, fd, ch):\n"
                "        self.fd, self.settings, self.name_addr, self.mode = fd, 0, 0, 0\n"
                "    def describe(self): return 'mock'\n"
                "    def read(self, addr, ln, quiet=True): return bytes(ln)\n"
            )
        old_cwd = os.getcwd()
        try:
            os.chdir(self.td)
            etm.run_esc_4way_action(
                device="/dev/null", action="read", backup_path="bare_backup.json",
                esc_4way_path=fake_e4_path,
            )
            self.assertTrue(os.path.isfile(os.path.join(self.td, "bare_backup.json")))
        finally:
            os.chdir(old_cwd)
            sys.modules.pop("esc_4way", None)


class TestWave4SotaPromotions(unittest.TestCase):
    """Regression & A/B parity tests for Wave 4 Phase B SOTA promotions."""

    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="w4_sota_")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_solve_2d_halfplane_qp_feasible_infeasible_and_adversarial(self):
        import rl_policy_np as rp
        # 1) Single wall vx <= 0.1 with v_nom=(0.8, 0.6), vmax=1.0 -> exact minimum intervention (0.1, 0.6)
        ln = rp.make_halfplane(-1.0, 0.0, -0.1)
        self.assertIsNotNone(ln)
        vx, vy, feas = rp.solve_2d_halfplane_qp(0.8, 0.6, [ln], vmax=1.0)
        self.assertTrue(feas)
        self.assertAlmostEqual(vx, 0.1, places=5)
        self.assertAlmostEqual(vy, 0.6, places=5)

        # 2) Infeasible opposing walls (vx <= -0.3 and vx >= +0.3) -> exact minimax vx=0.0 AND minimum-intervention vy
        l_a = rp.make_halfplane(-1.0, 0.0, 0.3)   # -vx >= 0.3 -> vx <= -0.3
        l_b = rp.make_halfplane(1.0, 0.0, 0.3)    # +vx >= 0.3
        vx_m, vy_m, feas_m = rp.solve_2d_halfplane_qp(0.4, 0.2, [l_a, l_b], vmax=1.0)
        self.assertFalse(feas_m)
        self.assertAlmostEqual(vx_m, 0.0, places=5)
        self.assertAlmostEqual(vy_m, 0.2, places=5)
        self.assertLessEqual(math.hypot(vx_m, vy_m), 1.0 + 1e-6)
        # RT3-01b: hovering v_nom=(0,0) in infeasible opposing walls MUST stay near (0,0), NEVER fling to vmax!
        vx_h, vy_h, feas_h = rp.solve_2d_halfplane_qp(0.0, 0.0, [l_a, l_b], vmax=2.0)
        self.assertFalse(feas_h)
        self.assertLessEqual(math.hypot(vx_h, vy_h), 1e-4)

        # 3) Fixed static wall honored when extra_line conflicts with it
        l_stat = rp.make_halfplane(-1.0, 0.0, 0.0)   # vx <= 0
        l_dyn = rp.make_halfplane(1.0, 0.0, 0.4)     # vx >= 0.4 (infeasible with static)
        vx_f, vy_f, feas_f = rp.solve_2d_halfplane_qp(0.5, 0.0, [l_stat, l_dyn], vmax=1.0, num_fixed_lines=1)
        self.assertFalse(feas_f)
        self.assertLessEqual(vx_f, 1e-5, "Fixed static barrier violated: vx=%.4f" % vx_f)

        # 4) Adversarial inputs: zero normal, NaN, Inf, vmax <= 0, overflow-prone huge coords, unnormalized dir
        self.assertIsNone(rp.make_halfplane(0.0, 0.0, 1.0))
        self.assertIsNone(rp.make_halfplane(float("nan"), 1.0, 0.0))
        self.assertEqual(rp.solve_2d_halfplane_qp(float("nan"), 0.5, [ln], vmax=1.0), (0.0, 0.0, True))
        self.assertEqual(rp.solve_2d_halfplane_qp(0.5, 0.5, [ln], vmax=-1.0), (0.0, 0.0, True))
        # MC-W4-BUG-2a: INF/NaN/huge (1e160) & unnormalized lines must NEVER leak NaN from LP1 disc
        for bad_lines in (
            [(0.0, float("inf"), 1.0, 0.0)],
            [(float("nan"), 0.0, 0.0, 1.0)],
            [(1e160, 0.0, 0.0, 1.0)],
            [(1e160, 0.0, 0.0, -1.0)],
            [(0.1, 0.0, 0.0, -3.0)],  # unnormalized direction
        ):
            vx_a, vy_a, _ = rp.solve_2d_halfplane_qp(0.5, 0.2, bad_lines, vmax=1.0)
            self.assertTrue(math.isfinite(vx_a) and math.isfinite(vy_a), "Non-finite QP on %r" % (bad_lines,))
            self.assertLessEqual(math.hypot(vx_a, vy_a), 1.0 + 1e-6)
        sh = rp.SafetyShield(mode="cbf_qp")
        sv_inf, nr_inf, rm_inf, _ = sh.filter_vel(
            [0.5, 0.0], np.full(rp.N_DEPTH, 4.0, np.float32), np.full(rp.N_LIDAR, 4.0, np.float32),
            vmax=1.0, extra_lines=[(0.0, float("inf"), 1.0, 0.0), (1e160, 0.0, 0.0, 1.0)],
        )
        self.assertTrue(np.all(np.isfinite(sv_inf)) and math.isfinite(nr_inf) and math.isfinite(rm_inf))
        # MC-W4-BUG-2b: DepthObstacleMemory must survive non-finite pose/yaw without ValueError
        dm = rp.DepthObstacleMemory(ttl_s=10.0, max_cells=128)
        b_nan_p = dm.update_bins72(10.0, float("nan"), 0.0, 0.0, 1.0, np.full(72, 150.0))
        b_nan_y = dm.update_bins72(10.1, 0.0, 0.0, float("nan"), 1.0, np.full(72, 150.0))
        m_cm, m_d32 = dm.update_depth32(10.2, float("nan"), float("inf"), 0.0, 1.0, np.full(rp.N_DEPTH, 1.5))
        self.assertTrue(np.all(np.isfinite(b_nan_p)) and np.all(np.isfinite(b_nan_y)))
        self.assertTrue(np.all(np.isfinite(m_cm)) and m_d32.size == rp.N_DEPTH)
        self.assertTrue(np.all(np.isfinite(dm.project_bins72_cm(float("nan"), 0.0, 0.0))))
        self.assertEqual(dm.count, 0)

    def test_safety_shield_cbf_qp_tangent_preservation_and_corner_handling(self):
        import rl_policy_np as rp
        sh_cbf = rp.SafetyShield(hard_standoff=0.92, mode="cbf_qp")
        sh_leg = rp.SafetyShield(hard_standoff=0.92, mode="legacy")
        # 1) Wall directly ahead at 1.02 m with diagonal cmd [0.7, 0.6]:
        #    CBF-QP removes unsafe inward vx while preserving tangential vy!
        db = np.full(rp.N_DEPTH, np.inf, dtype=np.float32)
        db[15:17] = 1.02  # ~+-1.25 deg directly ahead
        vh_cbf, _, _, act_cbf = sh_cbf.filter_vel([0.7, 0.6], db, None, vmax=1.0)
        vh_leg, _, _, _ = sh_leg.filter_vel([0.7, 0.6], db, None, vmax=1.0)
        self.assertTrue(act_cbf)
        self.assertLess(float(vh_cbf[0]), 0.20)
        self.assertGreater(float(vh_cbf[1]), 0.50, "CBF-QP failed to preserve tangential velocity: %s" % vh_cbf)
        self.assertGreater(float(vh_cbf[1]), float(vh_leg[1]) + 0.30)

        # 2) Symmetric corner (+38 deg and -38 deg encroached at 0.78 m) -> clean backward escape
        db_corner = np.full(rp.N_DEPTH, np.inf, dtype=np.float32)
        db_corner[0] = 0.78
        db_corner[-1] = 0.78
        vh_c, _, _, act_c = sh_cbf.filter_vel([0.5, 0.0], db_corner, None, vmax=1.0)
        self.assertTrue(act_c)
        self.assertLess(float(vh_c[0]), -0.10)
        self.assertLess(abs(float(vh_c[1])), 0.05)

        # 3) Open space with ||v_nom|| > vmax clamps cleanly without false shield active flag
        vh_open, _, _, act_open = sh_cbf.filter_vel([3.0, 0.0], None, None, vmax=1.0)
        self.assertFalse(act_open)
        self.assertAlmostEqual(float(vh_open[0]), 1.0, places=5)

        # 3b) RT3-01b: Narrow 1.40 m corridor (+-84.4 deg at 0.70 m) & asymmetric 40/90 cm corridor must NEVER fling!
        idx_l = int(np.argmin(np.abs(rp.LIDAR_AZ - math.pi / 2.0)))
        idx_r = int(np.argmin(np.abs(rp.LIDAR_AZ + math.pi / 2.0)))
        lr_140 = np.full(rp.N_LIDAR, 8.0, dtype=np.float32)
        lr_140[idx_l] = 0.70
        lr_140[idx_r] = 0.70
        for v_in in ([0.0, 0.0], [0.2, 0.0]):
            vh_cor, _, _, _ = sh_cbf.filter_vel(v_in, None, lr_140, vmax=2.0)
            self.assertLessEqual(math.hypot(float(vh_cor[0]), float(vh_cor[1])), 0.35)
        lr_asym = np.full(rp.N_LIDAR, 8.0, dtype=np.float32)
        lr_asym[idx_l] = 0.40  # left wall close -> gently center right (vy < 0) without flinging!
        lr_asym[idx_r] = 0.90
        vh_asym, _, _, _ = sh_cbf.filter_vel([0.0, 0.0], None, lr_asym, vmax=2.0)
        self.assertLess(float(vh_asym[1]), -0.10)
        self.assertLessEqual(math.hypot(float(vh_asym[0]), float(vh_asym[1])), 0.40)

        # 3c) RT3-02b: 0.0 m all-around contact must stop dead (active=True), NOT bypass shield!
        vh_zero, min_z, rm_z, act_z = sh_cbf.filter_vel([1.0, 0.0], None, np.zeros(rp.N_LIDAR, np.float32), vmax=2.0)
        self.assertEqual(min_z, 0.0)
        self.assertEqual(rm_z, 0.0)
        self.assertTrue(act_z)
        self.assertLessEqual(math.hypot(float(vh_zero[0]), float(vh_zero[1])), 1e-4)

        # 4) Invalid mode raises ValueError
        with self.assertRaises(ValueError):
            rp.SafetyShield(mode="unknown_mode")

    def test_lc_nn_match_bfmatcher_exact_parity_and_adversarial(self):
        import lc
        rng = np.random.RandomState(7)

        def ref_nn(d0, d1, mc):
            S = d0 @ d1.T
            S = np.where(np.isfinite(S), S, -np.inf)
            i1 = S.argmax(1)
            i0 = S.argmax(0)
            idx0 = np.arange(len(d0))
            ok = (i0[i1] == idx0) & (S[idx0, i1] >= mc)
            return np.stack([np.where(ok)[0], i1[ok]], 1).astype(np.int64)

        for dim in (256, 64):
            a = rng.randn(256, dim).astype(np.float32)
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            b = rng.randn(256, dim).astype(np.float32)
            # Scale isotropic noise by 1/sqrt(dim) so ||noise|| ~ 0.35 -> cos ~ 0.94 (> 0.75)
            b[:40] = a[:40] + (0.35 / math.sqrt(dim)) * rng.randn(40, dim).astype(np.float32)
            b /= np.linalg.norm(b, axis=1, keepdims=True)
            m_ref = ref_nn(a, b, 0.75)
            m_new = lc.nn_match(a, b, 0.75)
            self.assertGreaterEqual(len(m_new), 35)
            np.testing.assert_array_equal(m_new, m_ref)

        # Non-unit descriptor fallback matches cosine/dot reference
        nu0 = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
        nu1 = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
        np.testing.assert_array_equal(lc.nn_match(nu0, nu1, 3.5), np.array([[0, 0], [1, 1]], dtype=np.int64))

        # Adversarial: mismatched dims, NaN min_cos, min_cos > 1.0, Inf rows
        self.assertEqual(lc.nn_match(np.ones((4, 32), np.float32), np.ones((4, 64), np.float32), 0.75).shape, (0, 2))
        self.assertEqual(lc.nn_match(a[:5], b[:5], float("nan")).shape, (0, 2))
        self.assertEqual(lc.nn_match(a[:5], a[:5], 1.5).shape, (0, 2))
        a_inf = a[:5].copy()
        a_inf[1, 0] = np.inf
        m_inf = lc.nn_match(a_inf, a[:5], 0.9)
        self.assertEqual(m_inf.tolist(), [[0, 0], [2, 2], [3, 3], [4, 4]])

    def test_lc_pcm_gnc_tls_rejects_50pct_corridor_aliases_and_closes_loop(self):
        import lc
        # Synthetic 120-node loop where nodes 100..119 revisit nodes 0..19 (true overlap!), with 1.8 m drift
        n_lap = 100
        n = 120
        th = np.arange(n, dtype=np.float64) * (2.0 * math.pi / n_lap)
        gt = np.c_[6.0 * np.cos(th) - 6.0, 6.0 * np.sin(th), np.zeros(n),
                   np.arctan2(np.sin(th + math.pi / 2), np.cos(th + math.pi / 2))]
        # Inject smooth accumulated drift reaching (1.6, -0.8, 0.3) m and +6 deg at lap closure
        frac = np.linspace(0.0, 1.0, n)
        x0 = gt.copy()
        x0[:, 0] += 1.6 * frac
        x0[:, 1] -= 0.8 * frac
        x0[:, 2] += 0.3 * frac
        x0[:, 3] = lc._wrap_angle(x0[:, 3] + np.radians(6.0) * frac)
        e2s_open = float(np.linalg.norm(x0[n_lap, :3] - x0[0, :3]))
        self.assertGreater(e2s_open, 1.4)

        def _rel(pa, pb):
            d = pb[:3] - pa[:3]
            ca, sa = math.cos(pa[3]), math.sin(pa[3])
            return np.array([ca * d[0] + sa * d[1], -sa * d[0] + ca * d[1], d[2]]), float(lc._wrap_angle(pb[3] - pa[3]))

        odo_dp = np.zeros((n - 1, 3), dtype=np.float64)
        odo_dy = np.zeros(n - 1, dtype=np.float64)
        for i in range(n - 1):
            odo_dp[i], odo_dy[i] = _rel(x0[i], x0[i + 1])
        odo_st = 0.02 * np.linalg.norm(odo_dp, axis=1) + 0.005
        odo_sy = np.radians(0.1) + 0.01 * np.abs(odo_dy)

        # 20 true bidirectional loops (both m < j and m > j!) on overlap 0..19 <-> 100..119 + 20 gross false aliases (50% outliers!)
        rng = np.random.RandomState(11)
        loops, is_true = [], []
        for k in range(20):
            m, j = k, n_lap + k
            if k % 2 == 1:
                m, j = j, m  # bidirectional orientation tests m < j canonicalization!
            dp_t, dy_t = _rel(gt[m], gt[j])
            dp_t = dp_t + rng.normal(0.0, 0.02, size=3)
            dy_t = float(lc._wrap_angle(dy_t + rng.normal(0.0, math.radians(0.3))))
            loops.append((m, j, dp_t, dy_t, 0.05, math.radians(1.0)))
            is_true.append(True)
        for k in range(20):
            m = int(rng.randint(10, 50))
            j = int(rng.randint(60, 105))
            loops.append((m, j, rng.normal(0.0, 0.1, size=3), float(rng.uniform(-math.pi, math.pi)), 0.05, math.radians(1.0)))
            is_true.append(False)
        is_true = np.asarray(is_true, dtype=bool)

        X_opt, keep = lc.solve_pose_graph_4dof(x0, odo_dp, odo_dy, odo_st, odo_sy, loops, gate=5.0, method="pcm_gnc_tls")
        e2s_closed = float(np.linalg.norm(X_opt[n_lap, :3] - X_opt[0, :3]))
        fp_accepted = int(np.sum(keep & (~is_true)))
        tp_kept = int(np.sum(keep & is_true))
        self.assertEqual(fp_accepted, 0, "PCM+GNC-TLS accepted %d false corridor-alias loops!" % fp_accepted)
        self.assertGreaterEqual(tp_kept, 18, "PCM+GNC-TLS lost too many true bidirectional loops (%d/20)" % tp_kept)
        self.assertLess(e2s_closed, 0.05, "Loop failed to close: open=%.3f m -> closed=%.3f m" % (e2s_open, e2s_closed))

        # Edge cases: 0 loops, 1 node, NaN loop edge, invalid method
        X_0, k_0 = lc.solve_pose_graph_4dof(x0, odo_dp, odo_dy, odo_st, odo_sy, [], method="pcm_gnc_tls")
        np.testing.assert_allclose(X_0, x0)
        self.assertEqual(len(k_0), 0)
        X_1, k_1 = lc.solve_pose_graph_4dof(x0[:1], np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0), [(0, 0, np.zeros(3), 0.0, 0.05, 0.02)])
        self.assertEqual(X_1.shape, (1, 4))
        self.assertEqual(k_1.tolist(), [False])
        with self.assertRaises(ValueError):
            lc.solve_pose_graph_4dof(x0, odo_dp, odo_dy, odo_st, odo_sy, loops, method="bad_solver")

    def test_fuse_subgate_student_t_dcs_and_pcm_reset_blocks_alias_burst(self):
        import fuse
        I3 = np.eye(3)

        def _args(kernel="student_t", pcm_reset=True):
            return types.SimpleNamespace(
                sigma_p=0.3, sigma_yaw=2.0, q_p=0.3, q_yaw=0.3, q_gap=0.4,
                gap_cap=8.0, gate=fuse.CHI2_4_999, reset=5, init=3, ref_inl=80,
                latency=0.0, twin=None, twin_scale=1.5, twin_latency=0.4,
                twin_policy="always", twin_after=3.0, twin_only=False,
                wfb_down="", holdout=False, outage=0.0, rate=1.5, z_rate=0.3,
                yaw_rate=3.0, jump=1.0, td=0.0, kernel=kernel, pcm_reset=pcm_reset,
            )

        # 1) Sub-gate outlier (inside gate 18.47, d2 ~ 13.5): student_t and dcs must damp step vs legacy 'none'
        kicks = {}
        for kname in ("none", "student_t", "dcs", "huber"):
            fu = fuse.Fuser(_args(kernel=kname))
            fu.init(0.0, [(np.zeros(3), I3, np.zeros(3), I3, 100)] * 3)
            # Build steady state then inject a 1.8 m sub-gate kick (d2 ~ 13.5 < 18.47)
            self.assertTrue(fu.update(1.0, np.zeros(3), I3, np.zeros(3), I3, 100))
            ok = fu.update(2.0, np.zeros(3), I3, np.array([1.8, 0.0, 0.0]), I3, 100)
            self.assertTrue(ok, "Sub-gate fix unexpectedly rejected under %s" % kname)
            eigs = np.linalg.eigvalsh(0.5 * (fu.P + fu.P.T))
            self.assertGreater(float(eigs.min()), 0.0)
            kicks[kname] = float(fu.x[0])
        self.assertLess(kicks["student_t"], kicks["none"] * 0.75)
        self.assertLess(kicks["dcs"], kicks["none"] * 0.60)
        # RT3-04: _robust_weight must clamp negative d2 to [0, 1] and reject NaN/Inf with 0.0 for all kernels
        for kname in ("none", "student_t", "dcs", "huber"):
            fu_w = fuse.Fuser(_args(kernel=kname))
            for d2_neg in (-1e-12, -5.0):
                w_v = fu_w._robust_weight(d2_neg)
                self.assertTrue(math.isfinite(w_v) and 0.0 <= w_v <= 1.0)
            for d2_bad in (float("nan"), float("inf"), float("-inf")):
                self.assertEqual(fu_w._robust_weight(d2_bad), 0.0)

        # 2) pcm_consistent_cluster rejects random corridor-alias burst, accepts genuine 3-fix shift
        rng = np.random.RandomState(99)
        alias_burst = []
        for k in range(6):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            mag = rng.uniform(2.5, 6.5)
            alias_burst.append((np.zeros(3), I3, np.array([mag * math.cos(ang), mag * math.sin(ang), 0.1]), fuse.rz(rng.uniform(-1.0, 1.0)), 80))
        self.assertIsNone(fuse.Fuser.pcm_consistent_cluster(alias_burst, min_n=3))

        # Genuine +3.0 m post-outage shift (3 consistent fixes + 2 outliers + 1 NaN item)
        shift_pend = [
            alias_burst[0],
            (np.array([np.nan, 0.0, 0.0]), I3, np.zeros(3), I3, 80),
            (np.zeros(3), I3, np.array([3.00, 0.00, 0.0]), fuse.rz(0.02), 80),
            alias_burst[1],
            (np.zeros(3), I3, np.array([3.12, -0.05, 0.0]), fuse.rz(0.03), 80),
            (np.zeros(3), I3, np.array([2.94, 0.06, 0.0]), fuse.rz(0.01), 80),
        ]
        cl = fuse.Fuser.pcm_consistent_cluster(shift_pend, min_n=3)
        self.assertIsNotNone(cl)
        self.assertEqual(len(cl), 3)

        # 3) End-to-end run_one(): 6-frame random corridor-alias burst triggers 0 resets under PCM-Reset vs 1 hijack under legacy
        run_b = os.path.join(self.td, "run_burst")
        os.makedirs(run_b)
        burst_poses = [
            (7.5, 2.0, 0.2), (-8.2, 4.1, -0.1), (3.1, -9.4, 0.3),
            (-6.8, -7.2, 0.1), (9.5, -3.6, -0.2), (-4.0, 8.9, 0.2),
        ]
        with open(os.path.join(run_b, "frames.txt"), "w") as fp, open(os.path.join(run_b, "matches.txt"), "w") as fm:
            # 4 clean init/steady fixes at (0,0,0), then 6 random 7-10 m corridor-alias fixes, then 2 clean fixes
            for t in (1.0, 2.0, 3.0, 4.0):
                fp.write("%.1f 2 0.0 0.0 0.0 0 0 0 1\n" % t)
                fm.write("%.1f P:0 0 120 2 0.1\n" % t)
            for idx_b, t in enumerate((5.0, 6.0, 7.0, 8.0, 9.0, 10.0)):
                p_b = burst_poses[idx_b]
                fp.write("%.1f 2 %.3f %.3f %.3f 0 0 0 1\n" % (t, p_b[0], p_b[1], p_b[2]))
                fm.write("%.1f P:0 0 120 2 0.1\n" % t)
            for t in (11.0, 12.0):
                fp.write("%.1f 2 0.0 0.0 0.0 0 0 0 1\n" % t)
                fm.write("%.1f P:0 0 120 2 0.1\n" % t)
        est = (np.linspace(0.0, 13.0, 27), Rot.from_quat(np.tile([0.0, 0.0, 0.0, 1.0], (27, 1))), np.zeros((27, 3)))
        cal = {"T_i_c0": np.eye(4)}
        msg_pcm, out_pcm = fuse.run_one(_args(kernel="student_t", pcm_reset=True), run_b, est, cal)
        msg_leg, _ = fuse.run_one(_args(kernel="none", pcm_reset=False), run_b, est, cal)
        self.assertIn("resets 0", msg_pcm, "PCM-Reset hijacked on random alias burst: %s" % msg_pcm)
        self.assertIn("resets 1", msg_leg, "Expected legacy blind reset to hijack on 6-frame burst: %s" % msg_leg)
        self.assertLess(float(np.max(np.linalg.norm(out_pcm["rows"][:, 5:8], axis=1))), 0.1)

        # 4) Genuine consistent +8.0 m post-outage shift recovers in 3 fixes under PCM-Reset
        run_rec = os.path.join(self.td, "run_recover")
        os.makedirs(run_rec)
        with open(os.path.join(run_rec, "frames.txt"), "w") as fp, open(os.path.join(run_rec, "matches.txt"), "w") as fm:
            for t in (1.0, 2.0, 3.0, 4.0):
                fp.write("%.1f 2 0.0 0.0 0.0 0 0 0 1\n" % t)
                fm.write("%.1f P:0 0 120 2 0.1\n" % t)
            for t, dx in ((5.0, 8.00), (6.0, 8.08), (7.0, 7.95), (8.0, 8.02)):
                fp.write("%.1f 2 %.3f 0.0 0.0 0 0 0 1\n" % (t, dx))
                fm.write("%.1f P:0 0 120 2 0.1\n" % t)
        msg_rec, out_rec = fuse.run_one(_args(kernel="student_t", pcm_reset=True), run_rec, est, cal)
        self.assertIn("resets 1", msg_rec, "PCM-Reset failed to recover on genuine consistent shift: %s" % msg_rec)
        self.assertGreater(float(out_rec["rows"][-1, 5]), 7.0)

    def test_sp_onnx_post_fast_exact_parity_and_edge_cases(self):
        import sp_onnx
        self.assertIs(sp_onnx.sp_post_fast, sp_onnx.post)
        rng = np.random.RandomState(23)
        semi = rng.normal(-4.0, 1.8, size=(65, 60, 80)).astype(np.float32)
        semi[64] += 3.0  # realistic dustbin dominance
        coarse = rng.normal(0.0, 1.0, size=(256, 60, 80)).astype(np.float32)

        # Reference original sp_onnx.nms + sp_onnx.sample pipeline
        e = np.exp(semi - semi.max(0, keepdims=True))
        prob = (e / e.sum(0, keepdims=True))[:-1]
        h, w = prob.shape[1:]
        s = prob.transpose(1, 2, 0).reshape(h, w, 8, 8).transpose(0, 2, 1, 3).reshape(h * 8, w * 8)
        s = sp_onnx.nms(s, sp_onnx.NMS_R)
        s[:4] = -1; s[:, :4] = -1; s[-4:] = -1; s[:, -4:] = -1
        ys, xs = np.nonzero(s > sp_onnx.THRESH)
        sc_ref = s[ys, xs]
        o = np.argsort(-sc_ref, kind="stable")[:sp_onnx.MAX_KP]
        kp_ref = np.stack([xs[o], ys[o]], 1).astype(np.float32)
        d_norm = coarse / np.maximum(np.linalg.norm(coarse, axis=0, keepdims=True), 1e-12)
        desc_ref = sp_onnx.sample(kp_ref, d_norm)

        kp_new, sc_new, desc_new = sp_onnx.post(semi, coarse)
        self.assertEqual(len(kp_new), len(kp_ref))
        self.assertGreater(len(kp_new), 200)
        m_ref = {(int(x), int(y)): i for i, (x, y) in enumerate(kp_ref)}
        pairs = [(m_ref[(int(x), int(y))], j) for j, (x, y) in enumerate(kp_new) if (int(x), int(y)) in m_ref]
        self.assertEqual(len(pairs), len(kp_ref), "sp_onnx.post keypoint parity < 100%")
        i0 = [p[0] for p in pairs]
        i1 = [p[1] for p in pairs]
        cos = (desc_ref[i0] * desc_new[i1]).sum(axis=1)
        self.assertGreaterEqual(float(np.min(cos)), 0.999999)
        np.testing.assert_allclose(sc_new[i1], sc_ref[o][i0], atol=1e-6)

        # Edge cases: border=0, negative border/nms_r (RT3-06), empty detections, max_kp=0
        kp_b0, _, _ = sp_onnx.post(semi, coarse, border=0)
        self.assertGreater(len(kp_b0), 200)
        kp_nr, sc_nr, d_nr = sp_onnx.post(semi, coarse, nms_r=-2, border=-1)
        self.assertEqual(kp_nr.ndim, 2)
        self.assertEqual(d_nr.shape[1], 256)
        self.assertEqual(len(sc_nr), len(kp_nr))
        semi_empty = np.full((65, 16, 20), -20.0, dtype=np.float32)
        semi_empty[64] = 10.0
        kp_0, sc_0, d_0 = sp_onnx.post(semi_empty, coarse[:, :16, :20])
        self.assertEqual(kp_0.shape, (0, 2))
        self.assertEqual(sc_0.shape, (0,))
        self.assertEqual(d_0.shape, (0, 256))
        kp_k0, sc_k0, d_k0 = sp_onnx.post(semi, coarse, max_kp=0)
        self.assertEqual((kp_k0.shape, sc_k0.shape, d_k0.shape), ((0, 2), (0,), (0, 256)))

        # CLI --help works cleanly (Py3.6 add_subparsers fix)
        r_sp = subprocess.run([sys.executable, os.path.join(LOOPCLOSE_DIR, "sp_onnx.py"), "--help"],
                              capture_output=True, text=True)
        self.assertEqual(r_sp.returncode, 0, r_sp.stderr)
        self.assertIn("export", r_sp.stdout)


if __name__ == "__main__":
    unittest.main()
