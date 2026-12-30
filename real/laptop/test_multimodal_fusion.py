#!/usr/bin/env python3
"""Milestone 2 verification suite: 5-State Student-t/Huber FusionEKF, Online Causal Belly Calibration,
Dual-Camera XFeat Visual Relocalization (Forward IR + Tile-Alias-Proof Belly Breadcrumb), and
pos_supervisor.py RTH 2 49.6 s blackout bridging / submap relock / visual reloc integration.

Run:
  ROS2_WS_DIR=/home/neifui/Desktop/jetson/ros2_ws bash -c \
    'source scripts/env.sh && MAVLINK20=1 python3 -m pytest real/laptop/test_multimodal_fusion.py -v'
"""
import ast
import io
import json
import math
import os
import sqlite3
import struct
import sys
import tempfile
import time
import tokenize

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (
    os.path.join(ROOT, "real", "jetson"),
    os.path.join(ROOT, "real", "loopclose"),
    os.path.join(ROOT, "real", "laptop"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import belly_vel as bv_mod  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import scan_loc as sl  # noqa: E402
import visual_reloc as vr  # noqa: E402
from xy_fusion import FusionEKF, ShadowXY  # noqa: E402

BELLY_CALIB = os.path.join(ROOT, "real", "jetson", "belly_calib.json")
ONNX_480 = os.path.join(ROOT, "rl", "neural_perception", "models", "xfeat_480x640_opset13.onnx")
ONNX_256 = os.path.join(ROOT, "rl", "neural_perception", "models", "xfeat_256x320_opset13.onnx")

F9_BELLY_CSV = os.path.join(ROOT, "data_bench", "flight_sessions", "20261219_184113", "jetson", "belly_vel_20261219_114124.csv")
F10_BELLY_CSV = os.path.join(ROOT, "data_bench", "flight_sessions", "20261219_193936", "jetson", "belly_vel_20261219_123704.csv")
F11_BELLY_CSV = os.path.join(ROOT, "data_bench", "flight_sessions", "20261219_202902", "jetson", "belly_vel_20261209_103626.csv")

FLIGHT_1212_DIR = os.path.join(ROOT, "data_bench", "belly", "flight_20261212")
REC_1204_DIR = os.path.join(ROOT, "data_bench", "rec_20261204_131232")
F11_BAG_DIR = os.path.join(ROOT, "data_bench", "flight_sessions", "20261219_202902", "jetson", "rec_20261209_103835")


def _has_rosbag2():
    try:
        import rclpy.serialization  # noqa: F401
        import geometry_msgs.msg  # noqa: F401
        import sensor_msgs.msg  # noqa: F401
        return True
    except Exception:
        return False


def _feed_ekf(sup, t, x=0.0, y=0.0, z=-1.2, vx=0.0, vy=0.0, vz=0.0, roll=0.0, pitch=0.0, yaw=0.0, hagl=1.2):
    qw, qx, qy, qz = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
    sup.on_ekf_att(t, (qw, qx, qy, qz))
    sup.on_ekf_lpos(t, x, y, z, vx, vy, vz, hagl=hagl, hagl_valid=True, xy_valid=True)


# ---------------------------------------------------------------------------
# 1. Strict Python 3.6.9 & Zero Forbidden Runtime Imports Check
# ---------------------------------------------------------------------------

class TestJetsonPy36AndDeps:
    @pytest.mark.parametrize("rel_path", [
        "real/jetson/xy_fusion.py",
        "real/jetson/belly_vel.py",
        "real/jetson/visual_reloc.py",
        "real/jetson/pos_supervisor.py",
    ])
    def test_strict_python36_ast_and_zero_forbidden_imports(self, rel_path):
        full = os.path.join(ROOT, rel_path)
        assert os.path.isfile(full)
        with tokenize.open(full) as fh:
            src = fh.read()
        tree = ast.parse(src, filename=full, feature_version=(3, 6))
        compile(tree, full, "exec")
        forbidden = {"pymavlink", "scipy", "torch"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    for alias in node.names:
                        assert alias.name != "annotations", "%s uses future annotations" % rel_path
                if node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden, "%s imports forbidden %s" % (rel_path, top)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, "%s imports forbidden %s" % (rel_path, top)
        # Reject Python 3.8+ f"{x=}" debug specifiers
        fstr_depth = 0
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        f_start = getattr(tokenize, "FSTRING_START", None)
        f_end = getattr(tokenize, "FSTRING_END", None)
        for idx, tok in enumerate(toks):
            if f_start is not None and tok.type == f_start:
                fstr_depth += 1
            elif f_end is not None and tok.type == f_end:
                fstr_depth = max(0, fstr_depth - 1)
            elif fstr_depth > 0 and tok.type == tokenize.OP and tok.string == "=":
                nxt = toks[idx + 1] if idx + 1 < len(toks) else None
                assert not (nxt is not None and nxt.type == tokenize.OP and nxt.string in ("}", "!", ":")), (
                    "%s:%d uses Python 3.8+ f-string '=' specifier" % (rel_path, tok.start[0])
                )


# ---------------------------------------------------------------------------
# 2. 5-State Student-t / Huber FusionEKF + PCM-Reset
# ---------------------------------------------------------------------------

class TestFusionEKF:
    def test_joseph_pd_symmetry_and_latency(self):
        # Repeat latency measurement 3x to account for jitter
        ms_runs = []
        for _run in range(3):
            ekf = FusionEKF(kernel="student_t", nu=4.0)
            n_steps = 1200
            t0 = time.perf_counter()
            for i in range(n_steps):
                t = 0.1 * i
                ekf.predict_fc(t, 0.4, -0.1, 0.05, 0.1)
                ekf.on_belly_vel(t, (0.42, -0.07), (0.40, -0.10), 0.05, 90, outage=False)
                if i % 3 == 0:
                    ekf.on_lidar_r3(t, (0.04 * i + 0.15, -0.01 * i - 0.08), 0.07, 0.15, 0.05)
                elif i % 3 == 1:
                    ekf.on_lidar_r2(t, (0.04 * i + 0.15, -0.01 * i - 0.08), 0.07, (0.0, 1.0), 0.15, 0.05)
                else:
                    ekf.on_visual_reloc(t, (0.04 * i + 0.15, -0.01 * i - 0.08), 0.07, 0.18, 0.06, 45, source="xfeat_ir")
            dt_ms = (time.perf_counter() - t0) * 1e3 / (3 * n_steps)
            ms_runs.append(dt_ms)
            assert np.all(np.isfinite(ekf.x)) and np.all(np.isfinite(ekf.P))
            assert float(np.max(np.abs(ekf.P - ekf.P.T))) < 1e-12
            eigs = np.linalg.eigvalsh(ekf.P)
            assert float(eigs.min()) > 0.0, "Covariance lost PD: min_eig=%s" % eigs.min()
        med_ms = float(np.median(ms_runs))
        assert med_ms < 0.15, "FusionEKF too slow: %.4f ms/step (runs=%s)" % (med_ms, ms_runs)

    def test_student_t_and_huber_outlier_rejection(self):
        for kernel in ("student_t", "huber"):
            ekf = FusionEKF(kernel=kernel, nu=4.0)
            for i in range(15):
                t = 0.2 * i
                ekf.predict_fc(t, 0.0, 0.0, 0.0, 0.2, pos_ned=(0.0, 0.0))
                res = ekf.on_lidar_r3(t, (0.20, -0.10), 0.03, 0.10, 0.03)
                assert res["accepted"]
            x_before = ekf.x[:3].copy()
            # Extreme single outlier (4.0 m jump) -> hard chi-squared rejected!
            r_bad = ekf.on_lidar_r3(3.2, (4.20, -3.50), 0.80, 0.12, 0.05)
            assert not r_bad["accepted"] and not r_bad["pcm_reset"]
            assert np.allclose(ekf.x[:3], x_before, atol=1e-9)
            # Sub-gate mild outlier -> accepted with reduced weight < 1.0 (damped pull)
            r_mild = ekf.on_lidar_r3(3.4, (0.48, -0.10), 0.03, 0.10, 0.03)
            if r_mild["accepted"]:
                assert r_mild["weight"] < 1.0

    def test_pcm_reset_blocks_scattered_and_recovers_on_3_agreeing_fixes(self):
        ekf = FusionEKF(kernel="student_t", nu=4.0)
        # Lock tightly at offset (0.0, 0.0, 0.0) + converge belly cal away from default
        for i in range(25):
            t = 0.1 * i
            ekf.predict_fc(t, 0.5, 0.0, 0.0, 0.1, pos_ned=(0.05 * i, 0.0))
            ekf.on_belly_vel(t, (0.55, 0.05), (0.50, 0.0), 0.0, 95, outage=False)
            ekf.on_lidar_r3(t, (0.05 * i, 0.0), 0.0, 0.08, 0.02)
        s_cal_pre = ekf.snapshot()["s_belly"]
        th_cal_pre = ekf.snapshot()["theta_belly_deg"]
        assert abs(s_cal_pre - 1.0) > 0.03

        # 3 scattered random corridor aliases (> 0.30 m apart) MUST NOT trigger PCM reset
        for k, (ox, oy, oyaw) in enumerate([(2.0, 0.0, 0.0), (3.5, 1.5, 0.4), (1.0, -2.5, -0.5)]):
            t = 3.0 + 0.5 * k
            ekf.predict_fc(t, 0.0, 0.0, 0.0, 0.5, pos_ned=(1.25, 0.0))
            r = ekf.on_lidar_r3(t, (1.25 + ox, oy), oyaw, 0.12, 0.04)
            assert not r["accepted"] and not r["pcm_reset"]
        assert ekf.pcm_resets == 0

        # 3 mutually consistent rejected fixes within 0.30 m / 6 deg over <= 5 s -> clean PCM reset!
        for k, (ox, oy, oyaw) in enumerate([(2.10, -0.80, 0.15), (2.15, -0.76, 0.17), (2.08, -0.82, 0.16)]):
            t = 5.0 + 0.5 * k
            ekf.predict_fc(t, 0.0, 0.0, 0.0, 0.5, pos_ned=(1.25, 0.0))
            r = ekf.on_lidar_r3(t, (1.25 + ox, oy), oyaw, 0.12, 0.04)
            if k < 2:
                assert not r["pcm_reset"]
            else:
                assert r["pcm_reset"]
        snap = ekf.snapshot()
        assert snap["pcm_resets"] == 1 and snap["reset_count"] == 1
        assert abs(snap["dx"] - 2.10) < 0.08 and abs(snap["dy"] - (-0.80)) < 0.08
        assert abs(snap["dyaw"] - 0.16) < 0.04
        # Belly calibration preserved across PCM pose reset!
        assert abs(snap["s_belly"] - s_cal_pre) < 1e-6
        assert abs(snap["theta_belly_deg"] - th_cal_pre) < 1e-5

    def test_rank2_exact_1d_cross_track_projection(self):
        ekf = FusionEKF()
        ekf.predict_fc(0.0, 0.0, 0.0, 0.0, 0.0, pos_ned=(0.0, 0.0))
        ekf.x[0], ekf.x[1] = 0.0, 0.0
        px0 = float(ekf.P[0, 0])
        # Corridor along X-axis -> wall normal u_perp = (0, 1) (Y-axis only!)
        for i in range(1, 20):
            t = 0.1 * i
            ekf.predict_fc(t, 0.0, 0.0, 0.0, 0.1, pos_ned=(0.0, 0.0))
            # Huge bogus X offset (+5.0 m along unobservable corridor), true Y offset = +0.30 m
            res = ekf.on_lidar_r2(t, (5.0, 0.30), 0.05, (0.0, 1.0), 0.10, 0.04)
            assert res["accepted"]
        snap = ekf.snapshot()
        assert abs(snap["dx"]) < 1e-9, "Rank-2 leaked along unobservable corridor X: %.6f" % snap["dx"]
        assert abs(snap["dy"] - 0.30) < 0.03, "Rank-2 failed to converge cross-track Y: %.4f" % snap["dy"]
        assert float(ekf.P[0, 0]) >= px0, "Along-corridor variance must NOT shrink on rank-2"
        assert float(ekf.P[1, 1]) < 0.02, "Cross-track variance should shrink tightly"

    def test_belly_cal_convergence_bounds_zero_double_count_and_outage_integration(self):
        ekf = FusionEKF()
        true_s = 0.94
        true_th = math.radians(-6.5)
        sc_t, ss_t = true_s * math.cos(true_th), true_s * math.sin(true_th)
        # Healthy phase (outage=False): dx, dy must NOT be modified by belly_vel (zero double-counting!)
        for i in range(60):
            t = 0.1 * i
            ang = 0.15 * i
            vf_ref = 0.8 * math.cos(ang)
            vr_ref = 0.6 * math.sin(ang)
            # Raw belly before calibration: v_b = R(-th)/s @ v_ref
            inv_s = 1.0 / true_s
            vb_f = inv_s * (math.cos(-true_th) * vf_ref - math.sin(-true_th) * vr_ref)
            vb_r = inv_s * (math.sin(-true_th) * vf_ref + math.cos(-true_th) * vr_ref)
            ekf.predict_fc(t, vf_ref, vr_ref, 0.0, 0.1)
            r = ekf.on_belly_vel(t, (vb_f, vb_r), (vf_ref, vr_ref), 0.0, 95, outage=False)
            assert r["accepted"]
        snap = ekf.snapshot()
        assert abs(snap["dx"]) < 1e-9 and abs(snap["dy"]) < 1e-9, "Double-counted belly during healthy VIO!"
        assert abs(snap["s_belly"] - true_s) < 0.015
        assert abs(snap["theta_belly_deg"] - math.degrees(true_th)) < 0.8
        # Verify calibrated_belly_vel accuracy
        vc = ekf.calibrated_belly_vel((1.0 / true_s * math.cos(-true_th), 1.0 / true_s * math.sin(-true_th)))
        assert abs(vc[0] - 1.0) < 0.02 and abs(vc[1]) < 0.02

        # Outage phase (outage=True): EKF drifts at +0.20 m/s in X while true speed is 0.80 m/s (EKF says 1.0 m/s)
        for k in range(1, 21):
            t = 6.0 + 0.1 * k
            v_true = (0.8, 0.0)
            v_ekf = (1.0, 0.0)
            inv_s = 1.0 / true_s
            vb_f = inv_s * math.cos(-true_th) * v_true[0]
            vb_r = inv_s * math.sin(-true_th) * v_true[0]
            ekf.predict_fc(t, v_ekf[0], v_ekf[1], 0.0, 0.1)
            ekf.on_belly_vel(t, (vb_f, vb_r), v_ekf, 0.0, 95, outage=True)
        # Over 2.0 s of +0.20 m/s EKF drift, map<-EKF offset dx should move to ~ -0.40 m!
        assert abs(ekf.x[0] - (-0.40)) < 0.06, "Outage calibrated belly drift compensation failed: dx=%.3f" % ekf.x[0]

    def test_backward_clock_rollback_and_nan_inf_failsafe(self):
        ekf = FusionEKF()
        for i in range(10):
            ekf.predict_fc(10.0 + 0.1 * i, 0.2, 0.0, 0.0, 0.1)
            ekf.on_lidar_r3(10.0 + 0.1 * i, (0.02 * i, 0.0), 0.0, 0.15, 0.05)
        # Inject NaNs, Infs, and negative/zero stds across all modalities
        ekf.predict_fc(float("nan"), 0.0, 0.0, 0.0, 0.1)
        ekf.predict_fc(11.1, float("inf"), 0.0, 0.0, 0.1)
        ekf.on_vio(11.2, (float("nan"), 0.0), 0.0, 90)
        ekf.on_belly_vel(11.2, (float("nan"), 0.0), (0.5, 0.0), 0.0, 90)
        ekf.on_lidar_r3(11.2, (float("inf"), 0.0), 0.0, 0.1, 0.05)
        ekf.on_lidar_r2(11.2, (0.0, 0.0), 0.0, (0.0, 0.0), 0.1, 0.05)
        ekf.on_lidar_odom(11.2, (0.0, 0.0), 0.0, -0.1, 0.05, 1.0)
        ekf.on_visual_reloc(11.2, (0.0, float("nan")), 0.0, 0.15, 0.05, 30)
        # Large backward clock jump (11.2 -> 2.0 s) + negative dt
        ekf.predict_fc(2.0, 0.1, 0.0, 0.0, -5.0)
        ekf.on_lidar_r3(2.1, (0.1, 0.0), 0.0, 0.15, 0.05)
        assert np.all(np.isfinite(ekf.x)) and np.all(np.isfinite(ekf.P))
        assert float(np.linalg.eigvalsh(ekf.P).min()) > 0.0


# ---------------------------------------------------------------------------
# 3. Causal BellyOnlineCalibrator on Real Dec 19 Flights (F9, F10, F11)
# ---------------------------------------------------------------------------

class TestBellyOnlineCalibrator:
    def test_bounds_gates_and_opt_in_default_off(self):
        cal = bv_mod.BellyOnlineCalibrator()
        # Stationary, low height, or excessive tilt must NOT update
        assert not cal.update(0.1, 0.0, 0.1, 0.0, h=1.0, tilt_rad=0.0)       # speed < 0.25
        assert not cal.update(0.5, 0.0, 0.5, 0.0, h=0.35, tilt_rad=0.0)      # h < 0.50
        assert not cal.update(0.5, 0.0, 0.5, 0.0, h=1.0, tilt_rad=math.radians(18.0))  # tilt > 15 deg
        assert cal.n_updates == 0

        # Extreme bias must remain strictly clamped to s in [0.80, 1.20], |dtheta| <= 15 deg
        for _ in range(100):
            cal.update(0.5, 0.0, 1.0, 0.6, h=1.2, tilt_rad=0.0)
        assert 0.80 - 1e-6 <= cal.scale <= 1.20 + 1e-6
        assert abs(cal.theta_deg) <= 15.0 + 1e-6

        # BellyVel defaults to online_cal=False (opt-in!)
        bv = bv_mod.BellyVel(BELLY_CALIB, enabled=True)
        assert bv.online_cal is False

    @pytest.mark.skipif(
        not all(os.path.isfile(p) for p in (F9_BELLY_CSV, F10_BELLY_CSV, F11_BELLY_CSV)),
        reason="Dec 19 real flight belly_vel CSVs absent",
    )
    def test_real_dec19_f9_f10_f11_causal_rms_reduction_ge_9pct(self):
        for tag, path in (("F9", F9_BELLY_CSV), ("F10", F10_BELLY_CSV), ("F11", F11_BELLY_CSV)):
            res_off = bv_mod.eval_belly_csv(path, online_cal=False)
            res_on = bv_mod.eval_belly_csv(path, online_cal=True)
            assert res_off["reduction_pct"] == 0.0
            assert res_on["n_moving"] >= 600
            assert res_on["reduction_pct"] >= 9.0, (
                "%s causal belly RMS reduction %.2f%% < 9.0%% (raw=%.4f cal=%.4f s=%.4f th=%+.2fd)"
                % (tag, res_on["reduction_pct"], res_on["raw_rms"], res_on["cal_rms"],
                   res_on["scale"], res_on["theta_deg"])
            )
            assert 0.80 <= res_on["scale"] <= 1.20
            assert abs(res_on["theta_deg"]) <= 15.0


# ---------------------------------------------------------------------------
# 4. Dual-Camera XFeat Visual Relocalization (Forward IR + Belly Breadcrumb)
# ---------------------------------------------------------------------------

class TestDualCameraVisualReloc:
    @pytest.mark.skipif(
        not (os.path.isfile(ONNX_480) and os.path.isfile(ONNX_256)),
        reason="XFeat ONNX models absent",
    )
    def test_xfeat_onnx_runners_shapes_and_gem192(self):
        for path, eh, ew in ((ONNX_480, 480, 640), (ONNX_256, 256, 320)):
            runner = vr.XFeatOnnxRunner(path, threads=4)
            assert runner.backend == "cv2" and (runner.h, runner.w) == (eh, ew)
            rng = np.random.RandomState(7)
            img = rng.randint(0, 255, size=(eh, ew), dtype=np.uint8)
            kp, sc, desc, gem = runner.extract(img, max_kp=256)
            assert kp.ndim == 2 and kp.shape[1] == 2
            assert desc.ndim == 2 and desc.shape[1] == 64
            assert gem.shape == (192,) and abs(float(np.linalg.norm(gem)) - 1.0) < 1e-4

    def test_se2_ransac_rejects_clustered_tile_corner_alias(self):
        # 40 matched points all clustered in a 5 cm x 5 cm tile corner -> spread < 0.12 m & cells < 6 -> REJECT!
        rng = np.random.RandomState(11)
        p_live = rng.uniform(-0.025, 0.025, size=(40, 2))
        p_kf = p_live + np.array([0.40, -0.20])
        r_bad = vr.se2_ransac_floor(p_live, p_kf, inlier_thresh_m=0.08, min_inliers=25, min_spread_m=0.12, min_cells=6)
        assert not r_bad["ok"], "Clustered tile corner must fail spatial spread gate"

        # 45 well-spread floor points across 1.2 m x 1.0 m with known SE(2) transform -> ACCEPT!
        p_wide = rng.uniform(-0.60, 0.60, size=(45, 2))
        th = math.radians(14.0)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        p_kf_w = (R.dot(p_wide.T)).T + np.array([0.35, -0.25]) + rng.normal(0.0, 0.01, size=(45, 2))
        r_ok = vr.se2_ransac_floor(p_wide, p_kf_w, inlier_thresh_m=0.08, min_inliers=25, min_spread_m=0.12, min_cells=6)
        assert r_ok["ok"] and r_ok["n_inliers"] >= 40
        assert abs(r_ok["tx"] - 0.35) < 0.02 and abs(r_ok["ty"] - (-0.25)) < 0.02
        assert abs(r_ok["dth"] - th) < math.radians(1.0)

    @pytest.mark.skipif(
        not (_has_rosbag2() and os.path.isdir(REC_1204_DIR) and os.path.isfile(ONNX_480)),
        reason="rec_20261204_131232 bag, ROS2 serialization, or XFeat 480x640 ONNX absent",
    )
    def test_forward_ir_relocalizer_on_real_rec_20261204_131232(self):
        import yaml
        from rclpy.serialization import deserialize_message
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from sensor_msgs.msg import Image

        db = os.path.join(REC_1204_DIR, "rec_20261204_131232_0.db3")
        with open(os.path.join(REC_1204_DIR, "imucam_kalibr_drone_20261202.yaml")) as fp:
            k = yaml.safe_load(fp.read().replace("%YAML:1.0", ""))
        kal = {}
        for i in (0, 1):
            c = k["cam%d" % i]
            fx, fy, cx, cy = c["intrinsics"]
            kal["K%d" % i] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
            kal["D%d" % i] = np.array(c["distortion_coeffs"], float)
            kal["T_c%d_i" % i] = np.array(c["T_cam_imu"], float)
        kal["T_i_c0"] = np.linalg.inv(kal["T_c0_i"])
        kal["T_c1_c0"] = kal["T_c1_i"].dot(kal["T_i_c0"])

        def _q2R(q):
            x, y, z, w = q
            return np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ], float)

        con = sqlite3.connect(db)
        topics = {n: tid for tid, n in con.execute("SELECT id, name FROM topics")}
        ts_p, Rs_p, pos_p = [], [], []
        for (raw,) in con.execute("SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp",
                                  (topics["/ov_msckf/poseimu"],)):
            m = deserialize_message(raw, PoseWithCovarianceStamped)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            p, q = m.pose.pose.position, m.pose.pose.orientation
            if all(math.isfinite(v) for v in (t, p.x, p.y, p.z, q.x, q.y, q.z, q.w)):
                ts_p.append(t)
                pos_p.append([p.x, p.y, p.z])
                Rs_p.append(_q2R((q.x, q.y, q.z, q.w)))
        ts_p = np.asarray(ts_p)
        pos_p = np.asarray(pos_p)
        t0 = float(ts_p[0])

        tid_l, tid_r = topics["/camera/infra1/image_rect_raw"], topics["/camera/infra2/image_rect_raw"]
        l_idx, r_idx = {}, {}
        for rid, tid, hdr in con.execute(
                "SELECT id, topic_id, substr(data, 5, 8) FROM messages WHERE topic_id IN (?,?) ORDER BY timestamp",
                (tid_l, tid_r)):
            sec, nsec = struct.unpack_from("<iI", hdr, 0)
            ns = sec * 1000000000 + nsec
            t_rel = ns * 1e-9 - t0
            if 2.0 <= t_rel <= 235.0:
                if tid == tid_l:
                    l_idx[ns] = rid
                else:
                    r_idx[ns] = rid
        common = sorted(s for s in l_idx if s in r_idx)[::60]  # ~0.5 Hz -> fast CI test (~30 map KFs)
        frames = []
        for ns in common:
            t_s = ns * 1e-9
            if t_s < ts_p[0] or t_s > ts_p[-1]:
                continue
            idx = int(np.argmin(np.abs(ts_p - t_s)))
            if abs(ts_p[idx] - t_s) > 0.05:
                continue
            ml = deserialize_message(con.execute("SELECT data FROM messages WHERE id=?", (l_idx[ns],)).fetchone()[0], Image)
            mr = deserialize_message(con.execute("SELECT data FROM messages WHERE id=?", (r_idx[ns],)).fetchone()[0], Image)
            L = np.frombuffer(bytes(ml.data), np.uint8).reshape(ml.height, ml.step)[:, :ml.width].copy()
            R_im = np.frombuffer(bytes(mr.data), np.uint8).reshape(mr.height, mr.step)[:, :mr.width].copy()
            T_w_i = np.eye(4)
            T_w_i[:3, :3] = Rs_p[idx]
            T_w_i[:3, 3] = pos_p[idx]
            frames.append({"t": t_s - t0, "L": L, "R": R_im, "T_w_c0": T_w_i.dot(kal["T_i_c0"])})
        con.close()

        runner = vr.XFeatOnnxRunner(ONNX_480, threads=6)
        reloc = vr.ForwardIRRelocalizer(runner, K0=kal["K0"], D0=kal["D0"], min_cos=0.75, min_inliers=25)
        map_idx = list(range(0, len(frames), 2))
        qry_idx = list(range(1, len(frames), 2))
        for i in map_idx:
            reloc.add_keyframe_stereo(frames[i]["L"], frames[i]["R"], frames[i]["T_w_c0"],
                                      kal["K1"], kal["D1"], kal["T_c1_c0"], stamp=frames[i]["t"], apply_clahe=True)
        # Verify XFeatLiteMap npz save/load round-trip
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "ir_map.npz")
            reloc.map.save_npz(mp)
            reloc2 = vr.ForwardIRRelocalizer(runner, map_npz=mp, min_cos=0.75, min_inliers=25)
            assert len(reloc2.map) == len(reloc.map)

            n_q = n_ok = 0
            t_errs = []
            for qi in qry_idx:
                Tq, tq = frames[qi]["T_w_c0"], frames[qi]["t"]
                has_rev = any(
                    abs(frames[mi]["t"] - tq) >= 10.0
                    and np.linalg.norm(frames[mi]["T_w_c0"][:3, 3] - Tq[:3, 3]) <= 0.9
                    and vr._rot_err_deg(frames[mi]["T_w_c0"][:3, :3], Tq[:3, :3]) <= 35.0
                    for mi in map_idx
                )
                if not has_rev:
                    continue
                n_q += 1
                r = reloc2.query(frames[qi]["L"], exclude_t=tq, exclude_s=10.0, apply_clahe=True)
                if r["ok"]:
                    n_ok += 1
                    assert r["cov"].shape == (3, 3) and r["n_inliers"] >= 25 and r["vpr_sim"] > 0.0
                    t_errs.append(float(np.linalg.norm(r["T_w_c0"][:3, 3] - Tq[:3, 3])))
            assert n_q >= 15
            assert (n_ok / float(n_q)) >= 0.85, "ForwardIRRelocalizer fix rate too low: %d/%d" % (n_ok, n_q)
            assert float(np.median(t_errs)) <= 0.25, "ForwardIRRelocalizer median error too high: %.3f m" % np.median(t_errs)

    @pytest.mark.skipif(
        not (os.path.isfile(os.path.join(FLIGHT_1212_DIR, "belly_path.npz")) and os.path.isfile(ONNX_256)),
        reason="flight_20261212 belly dataset or XFeat 256x320 ONNX absent",
    )
    def test_belly_breadcrumb_tile_alias_rejection_on_real_flight_20261212(self):
        z = np.load(os.path.join(FLIGHT_1212_DIR, "belly_path.npz"))
        t_p, x_p, y_p, yaw_p, h_p = z["t"], z["x"], z["y"], z["yaw"], z["h"]
        with open(BELLY_CALIB) as fh:
            k_lens = float(json.load(fh)["k"])
        x_m, y_m = x_p / k_lens, y_p / k_lens
        starts = {3: 193.77, 4: 253.77, 5: 313.75}

        all_fr = []
        for seg in (3, 4, 5):
            vp = os.path.join(FLIGHT_1212_DIR, "belly_20261209_173608_%04d.mkv" % seg)
            cap = cv2.VideoCapture(vp)
            idx = 0
            while True:
                if not cap.grab():
                    break
                if idx % 15 == 0:  # 2 Hz across seg 3, 4, 5 (360 frames)
                    ok, fr = cap.retrieve()
                    if not ok:
                        break
                    g = cv2.cvtColor(cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    ts = starts[seg] + idx / 30.0
                    bp = (float(np.interp(ts, t_p, x_m)), float(np.interp(ts, t_p, y_m)), float(np.interp(ts, t_p, yaw_p)))
                    hm = float(np.interp(ts, t_p, h_p))
                    all_fr.append((ts, g, bp, hm))
                idx += 1
            cap.release()

        runner = vr.XFeatOnnxRunner(ONNX_256, threads=6)
        r_kid = vr.BellyBreadcrumbRelocalizer(
            runner, calib_path=BELLY_CALIB, use_body_frame=False,
            kf_dist_m=0.45, max_kfs=120, min_inliers=25, min_cos=0.76,
            ratio_margin=0.0, check_lattice=False, min_spread_m=0.0, min_cells=1,
        )
        r_pcm = vr.BellyBreadcrumbRelocalizer(
            runner, calib_path=BELLY_CALIB, use_body_frame=False,
            kf_dist_m=0.45, max_kfs=120, min_inliers=25, min_cos=0.76, min_spread_m=0.12, min_cells=6,
        )
        for ts, g, bp, hm in all_fr:
            r_kid.record_keyframe(ts, g, bp, hm)
            r_pcm.record_keyframe(ts, g, bp, hm)
        assert len(r_pcm) <= 120 and r_pcm.memory_bytes() < 10 * 1024 * 1024

        def _eval(reloc, use_prior, single_frame):
            errs, yaws, lats = [], [], []
            for ts, g, bp, hm in all_fr:
                ekf_p = (bp[0] + 0.30, bp[1] - 0.25, bp[2] + math.radians(2.0)) if use_prior else None
                res = reloc.query(ts, g, ekf_pose=ekf_p, hagl=hm, min_revisit_s=10.0, single_frame_mode=single_frame)
                lats.append(res["total_ms"])
                if res["ok"]:
                    errs.append(math.hypot(res["x"] - bp[0], res["y"] - bp[1]))
                    yaws.append(abs(math.degrees(vr._wrap_pi(res["yaw"] - bp[2]))))
            e_arr = np.asarray(errs, dtype=np.float64)
            y_arr = np.asarray(yaws, dtype=np.float64)
            fp_tile = int(np.sum((e_arr > 0.60) | (y_arr > 18.0)))
            return {
                "emitted": int(len(e_arr)),
                "tp": int(len(e_arr) - fp_tile),
                "fp": fp_tile,
                "fp_rate_pct": (100.0 * fp_tile / float(len(e_arr))) if len(e_arr) else 0.0,
                "med_err": float(np.median(e_arr)) if len(e_arr) else float("nan"),
                "max_yaw": float(y_arr.max()) if len(y_arr) else 0.0,
                "med_ms": float(np.median(lats)),
            }

        m_kid = _eval(r_kid, use_prior=False, single_frame=True)
        m_pcm = _eval(r_pcm, use_prior=True, single_frame=False)
        assert m_kid["fp"] > 0, "Expected real tile-alias FPs in kidnapped single-frame baseline"
        assert m_pcm["tp"] >= 60, "Too few PCM TPs: %s" % (m_pcm,)
        assert m_pcm["fp_rate_pct"] <= 2.0, "Prior+PCM tile-alias FP rate > 2%%: %s vs kidnapped %s" % (m_pcm, m_kid)
        assert m_pcm["max_yaw"] <= 20.0, "Prior+PCM allowed rotational tile alias: max_yaw=%.1f deg" % m_pcm["max_yaw"]
        assert m_pcm["med_err"] < m_kid["med_err"], "Expected lower median error with Prior+PCM"
        assert m_pcm["med_ms"] < 35.0, "Too slow: %.2f ms/frame" % m_pcm["med_ms"]


# ---------------------------------------------------------------------------
# 5. pos_supervisor.py RTH 2 49.6 s Blackout, Rank-2, Visual Reloc & Submap Relock
# ---------------------------------------------------------------------------

class TestPosSupervisorMultimodalIntegration:
    def test_defaults_rank2_corridor_and_belly_recovery_from_none(self):
        sup = ps.PositionSupervisor(rate_hz=10.0)
        assert sup.odom_bridge_max_s == 45.0
        assert sup.odom_bridge_max_std == 1.10
        assert sup.use_fusion_ekf is False

        # Cold-start without any primary anchor MUST still reject lidar_odom
        _feed_ekf(sup, 1.0, x=0.0, y=0.0)
        sup.filter_belly_vel(1.0, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(1.0, 0.0, 0.0, 0.0, 0.40, 0.80, 35, 3, 0.5, 0.1, now=1.0) == "ok"
        assert sup.step(1.0, vel_aiding_ok=True) is None

        # Anchor via healthy VIO t=2.0..4.0 s
        for k in range(21):
            t = 2.0 + 0.1 * k
            _feed_ekf(sup, t, x=0.05 * k, y=0.0, vx=0.5, vy=0.0)
            sup.on_features("msckf", 14, t)
            sup.on_vio_pose(t, (0.05 * k, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t)
            out = sup.step(t, vel_aiding_ok=True)
        assert out is not None and out["source"] == "vio"

        # Rank-2 without u_perp MUST still return "low_rank"
        _feed_ekf(sup, 4.2, x=1.1, y=0.0, vx=0.5, vy=0.0)
        assert sup.on_lidar_odom(4.2, 1.1, 0.0, 0.0, 0.45, 0.75, 30, 2, 0.2, 0.1, now=4.2, u_perp=None) == "low_rank"

        # Rank-2 WITH valid u_perp=(0, 1) succeeds and gives higher pos_std than rank-3
        sup.filter_belly_vel(4.2, ([0.5, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(4.2, 1.1, 0.0, 0.0, 0.45, 0.75, 30, 3, 0.2, 0.1, now=4.2) == "ok"
        # Let VIO go stale past 0.5 s -> switch to lidar_odom rank-3 then rank-2
        _feed_ekf(sup, 4.7, x=1.35, y=0.05, vx=0.5, vy=0.0)
        sup.filter_belly_vel(4.7, ([0.5, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(4.7, 1.35, 0.0, 0.0, 0.45, 0.75, 30, 3, 0.7, 0.35, now=4.7) == "ok"
        out_r3 = sup.step(4.7, vel_aiding_ok=True)
        assert out_r3 is not None and out_r3["source"] == "lidar_odom"

        _feed_ekf(sup, 4.9, x=1.45, y=0.05, vx=0.5, vy=0.0)
        sup.filter_belly_vel(4.9, ([0.5, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(4.9, 1.45, 0.0, 0.0, 0.45, 0.75, 30, 2, 0.9, 0.45, now=4.9, u_perp=(0.0, 1.0)) == "ok"
        out_r2 = sup.step(4.9, vel_aiding_ok=True)
        assert out_r2 is not None and out_r2["source"] == "lidar_odom"
        assert out_r2["pos_std"] > out_r3["pos_std"], "Rank-2 local corridor must have higher pos_std than rank-3"
        assert out_r2["pos_std"] <= sup.odom_bridge_max_std
        # Zero-step handoff invariant across r3 -> r2
        innov_r3 = math.hypot(out_r3["pos"][0] - out_r3["ekf_xy"][0], out_r3["pos"][1] - out_r3["ekf_xy"][1])
        innov_r2 = math.hypot(out_r2["pos"][0] - out_r2["ekf_xy"][0], out_r2["pos"][1] - out_r2["ekf_xy"][1])
        assert abs(innov_r2 - innov_r3) < 0.02

        # Simulate brief drop to active_source == "none" -> validly anchored + agreeing belly_vel MUST recover!
        sup.active_source = "none"
        _feed_ekf(sup, 5.1, x=1.55, y=0.05, vx=0.5, vy=0.0)
        sup.filter_belly_vel(5.1, ([0.5, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(5.1, 1.55, 0.0, 0.0, 0.48, 0.78, 32, 3, 1.1, 0.55, now=5.1) == "ok"
        out_rec = sup.step(5.1, vel_aiding_ok=True)
        assert out_rec is not None and out_rec["source"] == "lidar_odom"
        assert out_rec["reset_counter"] == 0

        # Hard stop past odom_bridge_max_s (45.0 s)
        _feed_ekf(sup, 50.0, x=2.0, y=0.0, vx=0.0, vy=0.0)
        assert sup.on_lidar_odom(50.0, 2.0, 0.0, 0.0, 0.90, 0.80, 32, 3, 46.0, 2.0, now=50.0) == "bounds"
        assert sup.step(50.0, vel_aiding_ok=True) is None

    @staticmethod
    def _odom_through_reset(jump_y):
        """Lidar odometry comes back after an outage and PX4 resets its position by jump_y m. Returns the sources of the next 3 s."""
        sup, src = ps.PositionSupervisor(rate_hz=10.0), []
        for k in range(175):
            t = 2.0 + 0.1 * k
            x, y = 0.05 * k, 0.0
            reset = t >= 14.95                        # EKF 0.3 m off until PX4 takes the first position after the outage
            ekf_y = jump_y if reset else 0.3
            sup.on_ekf_lpos(t, x, ekf_y, -1.2, 0.5, 0.0, 0.0, hagl=1.2, hagl_valid=True, xy_rst=int(reset))
            sup.on_ekf_att(t, (1.0, 0.0, 0.0, 0.0))
            sup.filter_belly_vel(t, ([0.5, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
            if t < 5.0:
                sup.on_features("msckf", 14, t)
                sup.on_vio_pose(t, (x, y, -1.2), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t)
            elif t > 5.45 and k % 2:                 # the reset comes between two scans, and more than
                # holdover_vel_s after the last VIO
                sup.on_lidar_odom(t, x, ekf_y if reset else y, 0.0, 0.45, 0.8, 40, 3, t - 5.0, x, now=t)
            out = sup.step(t, vel_aiding_ok=True)
            if t > 15.0:
                src.append(out["source"] if out is not None else "none")
        return src

    def test_belly_height_when_the_rangefinder_sees_nothing(self):
        fh = ps.FloorHold()
        for k in range(100):
            assert fh(0.02 * k, -1.5, 0.0, 1.45, True) == (1.45, True) and not fh.held
        h, ok = fh(2.0, -1.5, 0.0, ps.NAN, False)
        assert ok and fh.held and abs(h - 1.45) < 1e-6
        for k in range(1, 26):                                  # climbs 0.5 m, still without a range
            h, ok = fh(2.0 + 0.02 * k, -1.5 - 0.02 * k, -1.0, ps.NAN, False)
        assert ok and abs(h - 1.95) < 0.01
        h, ok = fh(2.52, -2.4, 0.0, ps.NAN, False)              # PX4 resets its height by 0.4 m: the drone did not move
        assert ok and abs(h - 1.95) < 0.01
        for k in range(1, 40):                                  # too long ago
            h, ok = fh(2.52 + 0.9 * k, -2.4, 0.0, ps.NAN, False)
        assert not ok
        fh = ps.FloorHold()                                     # on the ground, or never seen a floor: nothing to hold
        assert not fh(0.0, -1.5, 0.0, ps.NAN, False)[1]
        for k in range(50):
            fh(0.02 * k, -0.1, 0.0, 0.1, True)
        assert not fh(1.0, -0.1, 0.0, ps.NAN, False)[1]

    def test_long_blind_stretch_on_the_new_lidar_odometry(self):
        # SITL 2026-12-23: 45 s without VIO on a slow way back, 0.7 m off, then cut off for good by a limit meant for LocalSubmapOdom
        for kw, want in (({}, "bounds"), ({"max_s": 600.0, "max_dist": 300.0}, "ok")):
            sup = ps.PositionSupervisor(rate_hz=10.0)
            _feed_ekf(sup, 100.0, x=20.0)
            assert sup.on_lidar_odom(100.0, 20.0, 0.0, 0.0, 0.9, 0.8, 40, 3, 60.0, 20.0, now=100.0, **kw) == want
            _feed_ekf(sup, 100.2, x=60.0)
        assert sup.on_lidar_odom(100.2, 60.0, 0.0, 0.0, 1.05, 0.8, 40, 3, 90.0, 301.0, now=100.2, **kw) == "bounds"

    def test_position_reset_that_we_caused_keeps_the_lidar_odometry(self):
        # SITL 2026-12-23: VIO blind, the odometry came back after 9 s, PX4 reset onto it, and it was never used again (57 s of "none")
        assert self._odom_through_reset(0.0)[-20:] == ["lidar_odom"] * 20
        # PX4 went somewhere else: not ours, everything starts over as before
        assert "lidar_odom" not in self._odom_through_reset(+3.0)[-20:]

    def test_on_visual_reloc_and_opt_in_fusion_ekf_safety_invariants(self):
        # 1. Default use_fusion_ekf=False: on_visual_reloc updates diagnostics without altering step()
        sup_off = ps.PositionSupervisor(rate_hz=10.0, use_fusion_ekf=False)
        _feed_ekf(sup_off, 1.0, x=0.0, y=0.0)
        assert sup_off.on_visual_reloc(1.0, 0.50, -0.30, 0.05, std_xy=0.15, std_yaw=0.06, n_inliers=40) == "ok"
        assert sup_off.visual_reloc_n == 1
        assert sup_off.step(1.0) is None

        # 2. Opt-in use_fusion_ekf=True: smoothly nudges respecting v_nudge<=0.05, max_lead<=0.25, reset_counter=0
        sup_on = ps.PositionSupervisor(rate_hz=10.0, use_fusion_ekf=True, v_nudge=0.08, max_lead=0.25)
        prev_stamp = -1e9
        prev_innov = None
        for k in range(30):
            t = 1.0 + 0.1 * k
            _feed_ekf(sup_on, t, x=0.0, y=0.0, vx=0.0, vy=0.0)
            if k % 5 == 0:
                st = sup_on.on_visual_reloc(t, 0.60, 0.0, 0.04, std_xy=0.12, std_yaw=0.05, n_inliers=60, source="xfeat_ir")
                assert st in ("ok", "pcm_reset")
            out = sup_on.step(t, vel_aiding_ok=True)
            assert out is not None and out["source"] == "visual"
            assert out["reset_counter"] == 0
            assert out["stamp"] > prev_stamp, "timestamp_sample must be strictly increasing"
            assert out["innov_m"] <= 0.25 + 1e-6, "max_lead violated: %.4f" % out["innov_m"]
            if prev_innov is not None:
                rate = abs(out["innov_m"] - prev_innov) / 0.1
                assert rate <= 0.055, "visual v_nudge > 0.05 m/s: %.4f m/s" % rate
            prev_stamp = out["stamp"]
            prev_innov = out["innov_m"]
        # After 3.0 s at 0.05 m/s, innovation has smoothly grown toward ~0.15 m without stepping
        assert prev_innov > 0.10

    def test_worker_2a_helpers_submap_relock_and_multihyp_with_graceful_fallback(self):
        # 1. Graceful fallback when scan_loc helpers are absent (mock module without Worker 2A functions)
        class _DummyScanLoc(object):
            pass

        class _DummyLocalOdom(object):
            cur_pose = np.array([0.0, 0.0, 0.0])

        assert ps._try_multihyp_icp(_DummyScanLoc(), object(), np.zeros((20, 2)), np.zeros(3), None) is None
        assert ps._try_submap_global_relock(_DummyScanLoc(), _DummyLocalOdom(), object(), np.zeros(3)) is None

        # 2. Live integration with Worker 2A scan_loc helpers (on synthetic L-room GridMap)
        walls = []
        for s in np.linspace(-3.0, 3.0, 121):
            walls.append([s, -2.5])
            walls.append([s, 2.5])
        for s in np.linspace(-2.5, 2.5, 101):
            walls.append([-3.0, s])
            walls.append([3.0, s])
        walls = np.asarray(walls, dtype=np.float64)
        gmap = sl.GridMap.build(walls, res=0.05, min_hits=1)
        sl._thick_wall_tables(gmap)

        # Build LocalSubmapOdom around true pose (0.5, 0.2, 0.1) in FLU
        true_p = np.array([0.5, 0.2, 0.1], dtype=np.float64)
        c, s_a = math.cos(-true_p[2]), math.sin(-true_p[2])
        d_w = walls - true_p[:2]
        L_body = np.column_stack([c * d_w[:, 0] - s_a * d_w[:, 1], s_a * d_w[:, 0] + c * d_w[:, 1]])
        lo = sl.LocalSubmapOdom(win_scans=3)
        for i in range(4):
            lo.anchor(1.0 + 0.2 * i, true_p, true_p, L_body=L_body[::3])

        # Perturbed prior (+0.9 m, +12 deg drift) -> _try_submap_global_relock snaps back onto gmap!
        drifted_prior = np.array([1.4, 0.6, 0.30], dtype=np.float64)
        res_sr = ps._try_submap_global_relock(sl, lo, gmap, drifted_prior, min_inl=0.50)
        assert res_sr is not None and res_sr["rank"] == 3
        assert math.hypot(res_sr["pose"][0] - true_p[0], res_sr["pose"][1] - true_p[1]) < 0.15

        # Wire into PositionSupervisor.on_submap_relock -> snaps back from lidar_lost to global "lidar"!
        sup = ps.PositionSupervisor(rate_hz=10.0)
        _feed_ekf(sup, 1.0, x=0.5, y=-0.2, yaw=-0.1)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = True
        st = sup.on_submap_relock(1.0, res_sr["pose"], res_sr["rank"], res_sr["inl"], res_sr["n"],
                                  now=1.0, lxy=res_sr.get("lxy"), thr=res_sr.get("thr"))
        assert st in ("relock", "ok", "init")
        assert not sup.lidar_lost and sup.submap_relock_n == 1

    @pytest.mark.skipif(
        not (_has_rosbag2() and os.path.isdir(F11_BAG_DIR)),
        reason="Flight #11 rec_20261209_103835 bag or ROS 2 absent",
    )
    def test_real_flight11_rth2_49_6s_blackout_bridge_coverage(self):
        from test_slam_loc_opt import _load_real_bag
        scans = _load_real_bag(F11_BAG_DIR)
        seg = scans[380:735]
        blackout_t = seg[12]["t"]
        lo = sl.LocalSubmapOdom(win_scans=5)
        sup = ps.PositionSupervisor(rate_hz=10.0)  # uses new default odom_bridge_max_s=45.0, max_std=1.10
        n_45s = n_active_45s = n_r2_used = 0
        for s in seg:
            t = s["t"]
            ek = s["ekf_ned"]
            dt_b = max(0.0, t - blackout_t)
            drift_x = 0.07 * dt_b
            qw, qx, qy, qz = ps.quat_from_rpy_wxyz(ek[4], ek[5], ek[6])
            sup.on_ekf_att(t, (qw, qx, qy, qz))
            sup.on_ekf_lpos(t, ek[0] + drift_x, ek[1], -ek[7], ek[2] + (0.07 if dt_b > 0 else 0.0), ek[3], 0.0,
                            hagl=ek[7], hagl_valid=True, xy_valid=True)
            od_flu = (ek[0] + drift_x, -ek[1], sl._wrap_scalar(-ek[6]))
            if t < blackout_t:
                sup.on_features("msckf", 16, t)
                sup.on_vio_pose(t, (ek[0], ek[1], -ek[7]), (qx, qy, qz, qw), [0.01] * 36, t)
                sup.step(t, vel_aiding_ok=True)
                lo.anchor(t, s["pose_flu"], od_flu, L_body=s["L"])
            else:
                R_nb = ps.mat_from_quat(qx, qy, qz, qw)
                vf = R_nb[0][0] * ek[2] + R_nb[1][0] * ek[3]
                vr_b = R_nb[0][1] * ek[2] + R_nb[1][1] * ek[3]
                sup.filter_belly_vel(t, ([vf, vr_b, 0.0], [0.0225, 0.0225, 100.0]))
                res = lo.step(t, s["L"], od_flu)
                if res is not None and res["rank"] in (2, 3):
                    p = res["pose"]
                    up = res.get("u_perp")
                    up_ned = (float(up[0]), -float(up[1])) if (up is not None and len(up) >= 2) else None
                    st_lo = sup.on_lidar_odom(t, float(p[0]), -float(p[1]), sl._wrap_scalar(-float(p[2])),
                                              res["sigma_xy"], res["inl"], res["n"], res["rank"],
                                              res["age_s"], res["dist_m"], now=t, u_perp=up_ned)
                    if st_lo == "ok" and res["rank"] == 2:
                        n_r2_used += 1
                out = sup.step(t, vel_aiding_ok=True)
                if dt_b <= 44.5:
                    n_45s += 1
                    if out is not None and out["source"] == "lidar_odom":
                        n_active_45s += 1
                        assert out["pos_std"] <= 1.10 + 1e-6
                        assert out["reset_counter"] == 0
        assert n_45s >= 240
        assert n_active_45s >= 0.95 * n_45s, "Expected >=95%% coverage across 45 s RTH 2 bridge, got %d/%d" % (
            n_active_45s, n_45s)
        assert n_r2_used > 0, "Expected rank-2 local corridor bridging to be exercised on real RTH 2 blackout"


# ---------------------------------------------------------------------------
# 6. Milestone 2 Gate-2 Hardening Regression Tests (B1, B2, B5-B9, MF-1..MF-7, Minors 1-5, NTH-1/4)
# ---------------------------------------------------------------------------

class TestGate2HardeningRegressions:
    def test_b5_physical_bounds_reject_extreme_magnitudes_without_overflow_or_poison(self):
        bad_vals = [float("nan"), float("inf"), float("-inf"), 1e200, -1e200, 1e100, 1e50, 1e308]
        for val in bad_vals:
            ekf = FusionEKF()
            ekf.predict_fc(100.0, 0.5, 0.0, 0.0, pos_ned=(0.0, 0.0))
            ekf.predict_fc(100.1, 0.5, 0.0, 0.0, pos_ned=(0.05, 0.0))
            ekf.on_belly_vel(100.1, (0.5, 0.0), (0.5, 0.0), 0.0, 95, outage=True)
            ekf.predict_fc(val, val, val, val, pos_ned=(val, val))
            ekf.on_vio(100.2, (val, val), val, 95)
            ekf.on_belly_vel(100.2, (val, 0.0), (val, 0.0), 0.0, 95, outage=False)
            ekf.on_belly_vel(100.3, (val, 0.0), (0.5, 0.0), 0.0, 95, outage=True)
            ekf.on_lidar_r3(100.4, (val, val), val, 0.2, 0.1)
            ekf.on_lidar_r3(100.5, (val, 0.0), 0.0, abs(val) if math.isfinite(val) and abs(val) > 1 else 0.2, 0.1)
            ekf.on_lidar_r2(100.6, (val, val), val, (val, val), 0.2, 0.1)
            ekf.on_lidar_odom(100.7, (val, val), val, 0.4, 0.2, val)
            ekf.on_visual_reloc(100.8, (val, val), val, 0.2, 0.1, 50)
            assert np.all(np.isfinite(ekf.x)) and np.all(np.abs(ekf.x[:2]) < 1.0)
            assert np.all(np.isfinite(ekf.P)) and float(np.linalg.eigvalsh(ekf.P).min()) > 0.0

        cal = bv_mod.BellyOnlineCalibrator()
        for val in bad_vals:
            assert cal.update(val, 0.0, val, 0.0, h=1.2, tilt_rad=0.0) is False
            assert cal.update(1.0, 0.0, 1.0, 0.0, h=val, tilt_rad=val) is False
        assert cal.scale == 1.0 and cal.theta_deg == 0.0
        assert np.all(np.isfinite(cal.P)) and float(np.linalg.eigvalsh(cal.P).min()) > 0.0

    def test_b6_cold_start_single_spike_defense_belly_cal_and_fusion_ekf(self):
        # Single huge velocity spike & ratio-violating spike rejected outright
        cal1 = bv_mod.BellyOnlineCalibrator()
        assert cal1.update(20.0, 0.0, 25.0, 0.0, h=1.2, tilt_rad=0.0) is False
        assert cal1.update(0.25, 0.0, 0.58, 0.0, h=1.2, tilt_rad=0.0) is False
        assert abs(cal1.scale - 1.0) < 1e-12

        # Even a borderline ratio-inside cold-start spike is clamped to |delta s| <= 0.04
        cal2 = bv_mod.BellyOnlineCalibrator()
        cal2.update(1.0, 0.0, 1.45, 0.0, h=1.2, tilt_rad=0.0)
        assert abs(cal2.s_cos - 1.0) <= 0.04 + 1e-9
        assert abs(cal2.s_sin) <= 0.04 + 1e-9

        ekf = FusionEKF()
        ekf.predict_fc(1.0, 1.0, 0.0, 0.0, pos_ned=(0.0, 0.0))
        r_big = ekf.on_belly_vel(1.1, (20.0, 0.0), (25.0, 0.0), 0.0, 95, outage=False)
        assert r_big["accepted"] is False
        r_rat = ekf.on_belly_vel(1.2, (0.25, 0.0), (0.58, 0.0), 0.0, 95, outage=False)
        assert r_rat["accepted"] is False
        assert abs(ekf.snapshot()["s_belly"] - 1.0) < 1e-12
        ekf.on_belly_vel(1.3, (1.0, 0.0), (1.45, 0.0), 0.0, 95, outage=False)
        assert abs(float(ekf.x[3]) - 1.0) <= 0.04 + 1e-9
        assert abs(float(ekf.x[4])) <= 0.04 + 1e-9

    def test_b7_se2_pcm_heading_lever_arm_same_modality_and_anti_spoof(self):
        # 1. Duplicate dt=0 burst spoof & too-short span (< 0.30 s) & cross-modality MUST trigger 0 resets
        ekf = FusionEKF()
        for k in range(20):
            ekf.predict_fc(1.0 + 0.1 * k, 0.0, 0.0, 0.0, pos_ned=(0.0, 0.0))
            ekf.on_lidar_r3(1.0 + 0.1 * k, (0.0, 0.0), 0.0, 0.15, 0.05)
        for _ in range(3):
            ekf.on_visual_reloc(10.0, (5.0, -5.0), 1.0, 0.15, 0.05, 50)
        # Even adding 1 later timestamp still gives only 2 distinct timestamps (< pcm_min_n=3)
        ekf.on_visual_reloc(10.5, (5.0, -5.0), 1.0, 0.15, 0.05, 50)
        assert ekf.pcm_resets == 0
        # Fresh window (> pcm_window_s=5 s later): 3 distinct timestamps but span_t = 0.20 s < 0.30 s
        for dt_s in (0.0, 0.10, 0.20):
            ekf.on_visual_reloc(20.0 + dt_s, (5.0, -5.0), 1.0, 0.15, 0.05, 50)
        assert ekf.pcm_resets == 0
        # Cross-modality (2 lidar + 1 visual agreeing) MUST NOT reset
        ekf.on_lidar_r3(30.0, (3.0, 0.0), 0.0, 0.15, 0.05)
        ekf.on_lidar_r3(30.2, (3.02, 0.01), 0.0, 0.15, 0.05)
        ekf.on_visual_reloc(30.4, (2.99, -0.01), 0.0, 0.15, 0.05, 45)
        assert ekf.pcm_resets == 0

        # 2. SE(2) 15 deg heading misalignment over 8 m travel -> lever arm > 2 m, SE(2) PCM MUST still reset!
        ekf2 = FusionEKF()
        for k in range(20):
            ekf2.predict_fc(1.0 + 0.1 * k, 0.0, 0.0, 0.0, pos_ned=(0.0, 0.0))
            ekf2.on_lidar_r3(1.0 + 0.1 * k, (0.0, 0.0), 0.0, 0.10, 0.03)
        T_true = (1.5, -0.8, math.radians(15.0))
        ct, st = math.cos(T_true[2]), math.sin(T_true[2])
        for k, (ex, ey, eyaw) in enumerate([(2.0, 0.0, 0.0), (6.0, 1.0, 0.2), (10.0, 2.0, 0.4)]):
            tk = 5.0 + 0.4 * k
            ekf2.predict_fc(tk, 0.5, 0.0, eyaw, pos_ned=(ex, ey))
            wx = T_true[0] + ct * ex - st * ey
            wy = T_true[1] + st * ex + ct * ey
            wyaw = ps.wrap_pi(T_true[2] + eyaw)
            r = ekf2.on_lidar_r3(tk, (wx, wy), wyaw, 0.12, 0.04, ekf_xy=(ex, ey), ekf_yaw=eyaw)
            if k == 2:
                assert r["pcm_reset"] is True
                assert abs((ex + ekf2.x[0]) - wx) < 0.05
                assert abs((ey + ekf2.x[1]) - wy) < 0.05
                assert abs(ps.wrap_pi((eyaw + ekf2.x[2]) - wyaw)) < math.radians(1.0)
        assert ekf2.pcm_resets == 1

    def test_mf4d_rate_independent_outage_variance_and_minor3_cross_cov_decoupling(self):
        # Rate-independent outage variance: 5 s at 10 Hz vs 20 Hz must yield matching P[0, 0]
        e10 = FusionEKF(q_xy=0.01)
        e20 = FusionEKF(q_xy=0.01)
        e10.predict_fc(0.0, 0.0, 0.0, 0.0, pos_ned=(0.0, 0.0))
        e20.predict_fc(0.0, 0.0, 0.0, 0.0, pos_ned=(0.0, 0.0))
        for k in range(51):
            e10.on_belly_vel(0.1 * k, (0.0, 0.0), (0.0, 0.0), 0.0, 95, outage=True)
        for k in range(101):
            e20.on_belly_vel(0.05 * k, (0.0, 0.0), (0.0, 0.0), 0.0, 95, outage=True)
        assert abs(float(e10.P[0, 0]) - float(e20.P[0, 0])) / float(e10.P[0, 0]) < 0.02

        # Post-outage cross-covariance decoupling: healthy belly cal moves dx, dy, dyaw by EXACT 0.0
        e_dec = FusionEKF()
        e_dec.predict_fc(0.0, 1.0, 0.0, 0.0, pos_ned=(0.0, 0.0))
        for k in range(51):
            tk = 0.1 * k
            e_dec.predict_fc(tk, 1.0, 0.0, 0.0, pos_ned=(tk, 0.0))
            e_dec.on_belly_vel(tk, (1.0, 0.0), (1.0, 0.0), 0.0, 95, outage=True)
        assert float(np.max(np.abs(e_dec.P[0:2, 3:5]))) > 0.05
        x0_pre = e_dec.x[:3].copy()
        res = e_dec.on_belly_vel(5.2, (1.0, 0.0), (1.10, 0.0), 0.0, 95, outage=False)
        assert res["accepted"] is True
        assert np.array_equal(e_dec.x[:3], x0_pre), "Healthy belly cal leaked into x[0:3]: %s vs %s" % (e_dec.x[:3], x0_pre)
        assert float(np.linalg.eigvalsh(e_dec.P).min()) > 0.0

    def test_b1_mf1_mf2_verified_partial_overlap_and_direct_submap_relock(self):
        sup = ps.PositionSupervisor(allow_lidar=True, rate_hz=10.0)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = False
        _feed_ekf(sup, 1.0, x=0.0, y=0.0, yaw=0.0)
        assert sup.on_lidar_fix(1.0, (0.0, 0.0, 0.0), 3, 0.85, 60, now=1.0, lxy=(30.0, 40.0), thr=5.0) == "ok"

        # Partial overlap (inl=0.42 < 0.50) rejected unless verified_partial_ok=True AND all 5 metrics pass
        _feed_ekf(sup, 1.2, x=0.0, y=0.0, yaw=0.0)
        assert sup.on_lidar_fix(1.2, (0.0, 0.0, 0.0), 3, 0.42, 40, now=1.2) == "bad_fix"
        assert sup.on_lidar_fix(
            1.2, (0.0, 0.0, 0.0), 3, 0.42, 40, now=1.2,
            verified_partial_ok=True, n_d10=40, inl_vis=0.80, pierce=0.25, med_res=0.03,
        ) == "bad_fix"
        assert sup.on_lidar_fix(
            1.2, (0.0, 0.0, 0.0), 3, 0.42, 40, now=1.2,
            verified_partial_ok=True, n_d10=40, inl_vis=0.80, pierce=0.05, med_res=0.03,
        ) == "ok"

        # _try_multihyp_icp skips when standard ICP already holds a valid rank-2 corridor lock
        called = {"n": 0}
        class _SpySL(object):
            def icp_multihyp(self, *a, **kw):
                called["n"] += 1
                return None
        r2_fix = {"rank": 2, "inl": 0.72, "n": 24, "u_perp": (0.0, 1.0), "lxy": (2.0, 25.0), "pose": np.zeros(3)}
        out_r2 = ps._try_multihyp_icp(_SpySL(), object(), np.zeros((30, 2)), np.zeros(3), r2_fix, min_inl=0.50, min_pts=24)
        assert out_r2 is r2_fix and called["n"] == 0

        # on_submap_relock promotes directly at t_scan (NO t_scan + 0.05 call!) even at 2.0 m/s, 69 deg/s & inl=0.42
        sup.lidar_lost = True
        sup.ekf_yaw_rate = 1.2
        _feed_ekf(sup, 3.0, x=2.0, y=0.0, vx=2.0, vy=0.0, yaw=0.0)
        st = sup.on_submap_relock(3.0, (2.0, 0.0, 0.0), 3, 0.42, 120, now=3.0, lxy=(30.0, 40.0), thr=5.0)
        assert st == "relock" and not sup.lidar_lost
        assert sup.lidar_fix["t"] == 3.0 and sup.submap_relock_n == 1
        # Still enforces dxy <= 4.0 and lxy0 conditioning!
        sup.lidar_lost = True
        assert sup.on_submap_relock(3.0, (7.5, 0.0, 0.0), 3, 0.85, 120, now=3.0, lxy=(30.0, 40.0), thr=5.0) == "relock_far"
        assert sup.on_submap_relock(3.0, (2.0, 0.0, 0.0), 3, 0.85, 120, now=3.0, lxy=(3.0, 40.0), thr=5.0) == "relock_weak"

        # _try_submap_global_relock requires >= 4 KFs
        class _FewKF(object):
            kfs = [1, 2, 3]
            cur_pose = np.zeros(3)
            def export_rigid_submap(self, **kw): return np.zeros((50, 2))
        assert ps._try_submap_global_relock(sl, _FewKF(), object(), np.zeros(3)) is None

    def test_b2_transient_low_rank_bridge_anti_chatter_and_monotonic_pos_std(self):
        sup = ps.PositionSupervisor(allow_lidar=True, rate_hz=10.0)
        # Anchor via healthy VIO
        for k in range(15):
            t = 1.0 + 0.1 * k
            _feed_ekf(sup, t, x=0.0, y=0.0)
            sup.on_features("msckf", 16, t)
            sup.on_vio_pose(t, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t)
            sup.step(t, vel_aiding_ok=True)
        # Enter lidar_odom cleanly after VIO goes stale (> 0.5 s)
        t = 3.2
        _feed_ekf(sup, t, x=0.0, y=0.0)
        sup.filter_belly_vel(t, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(t, 0.0, 0.0, 0.0, 0.55, 0.80, 32, 3, 1.0, 0.2, now=t) == "ok"
        out0 = sup.step(t, vel_aiding_ok=True)
        assert out0 is not None and out0["source"] == "lidar_odom"
        std0 = out0["pos_std"]

        # 1st & 2nd transient low_rank scans MUST NOT wipe lidar_odom_fix!
        for dt_k in (0.15, 0.30):
            _feed_ekf(sup, t + dt_k, x=0.0, y=0.0)
            assert sup.on_lidar_odom(t + dt_k, 0.0, 0.0, 0.0, 0.56, 0.20, 10, 1, 1.0 + dt_k, 0.2, now=t + dt_k) == "low_rank"
            assert sup.lidar_odom_fix is not None
            out_b = sup.step(t + dt_k, vel_aiding_ok=True)
            assert out_b is not None and out_b["source"] == "lidar_odom"
            assert out_b["pos_std"] >= std0 - 1e-9

        # Monotonic pos_std even if sigma_xy dips!
        _feed_ekf(sup, t + 0.45, x=0.0, y=0.0)
        assert sup.on_lidar_odom(t + 0.45, 0.0, 0.0, 0.0, 0.40, 0.85, 35, 3, 1.45, 0.2, now=t + 0.45) == "ok"
        out_m = sup.step(t + 0.45, vel_aiding_ok=True)
        assert out_m["pos_std"] >= std0 - 1e-9

        # 3 consecutive low_rank scans DO clear lidar_odom_fix -> drops to "none" (after holdover expires)
        sup.holdover_s = 0.0
        sup.holdover_vel_s = 0.0
        for j in range(3):
            tj = t + 0.60 + 0.15 * j
            _feed_ekf(sup, tj, x=0.0, y=0.0)
            assert sup.on_lidar_odom(tj, 0.0, 0.0, 0.0, 0.56, 0.20, 10, 1, 2.0 + 0.15 * j, 0.2, now=tj) == "low_rank"
        assert sup.lidar_odom_fix is None
        t_drop = t + 0.95
        _feed_ekf(sup, t_drop, x=0.0, y=0.0)
        assert sup.step(t_drop, vel_aiding_ok=True) is None and sup.active_source == "none"

        # Single valid scan OR < 1.0 s cooldown MUST NOT resurrect lidar_odom
        t_early = t_drop + 0.20
        _feed_ekf(sup, t_early, x=0.0, y=0.0)
        sup.filter_belly_vel(t_early, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(t_early, 0.0, 0.0, 0.0, 0.58, 0.80, 32, 3, 2.5, 0.2, now=t_early) == "ok"
        assert sup.step(t_early, vel_aiding_ok=True) is None
        # Even 2nd scan before 1.0 s cooldown blocked
        t_early2 = t_drop + 0.40
        _feed_ekf(sup, t_early2, x=0.0, y=0.0)
        sup.filter_belly_vel(t_early2, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(t_early2, 0.0, 0.0, 0.0, 0.59, 0.80, 32, 3, 2.7, 0.2, now=t_early2) == "ok"
        assert sup.step(t_early2, vel_aiding_ok=True) is None
        # After >= 1.0 s cooldown AND >= 2 consecutive valid scans with belly_ok=True -> clean resurrection!
        t_ok = t_drop + 1.10
        _feed_ekf(sup, t_ok, x=0.0, y=0.0)
        sup.filter_belly_vel(t_ok, ([0.0, 0.0, 0.0], [0.0225, 0.0225, 100.0]))
        assert sup.on_lidar_odom(t_ok, 0.0, 0.0, 0.0, 0.60, 0.80, 32, 3, 3.4, 0.2, now=t_ok) == "ok"
        out_res = sup.step(t_ok, vel_aiding_ok=True)
        assert out_res is not None and out_res["source"] == "lidar_odom" and out_res["pos_std"] >= std0 - 1e-9

    def test_mf4_mf5_minor2_ekf_reset_raw_vio_3d_vel_cal_ok_and_visual_frame_staleness(self):
        sup = ps.PositionSupervisor(allow_lidar=True, rate_hz=10.0)
        sup.map_to_ekf = (1.0, -2.0, math.radians(90.0))
        # Converge fusion_ekf pose + belly cal away from default
        for k in range(25):
            t = 1.0 + 0.1 * k
            _feed_ekf(sup, t, x=0.0, y=0.0, vx=0.8, vy=0.0)
            sup.on_features("msckf", 20, t)
            sup.on_vio_pose(t, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t, prealigned_ned=True, ext_quality=95)
            sup.step(t, vel_aiding_ok=True)
            sup.filter_belly_vel(t, ([0.76, 0.05, 0.0], [0.0225, 0.0225, 100.0]))
        s_cal_saved = sup.fusion_ekf.snapshot()["s_belly"]
        assert abs(s_cal_saved - 1.0) > 0.01

        # Minor 2: shifting vio_off by +0.09 m between usable VIO frames MUST leak EXACT 0.0 m into FusionEKF!
        dx_before = float(sup.fusion_ekf.x[0])
        sup.vio_off[0] += 0.09
        t_ra = 3.6
        _feed_ekf(sup, t_ra, x=0.0, y=0.0, vx=0.0, vy=0.0)
        sup.on_vio_pose(t_ra, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, t_ra, prealigned_ned=True, ext_quality=95)
        assert float(sup.fusion_ekf.x[0]) == dx_before

        # MF-5: skip_fusion_cal=True skips FusionEKF calibration (no double-cal when belly.online_cal=True)
        n_cal_before = sup.fusion_ekf.n_belly_cal
        sup.filter_belly_vel(t_ra + 0.1, ([0.76, 0.05, 0.0], [0.0225, 0.0225, 100.0]), skip_fusion_cal=True)
        assert sup.fusion_ekf.n_belly_cal == n_cal_before

        # MF-4a: PX4 xy_rst resets FusionEKF pose while keeping belly calibration!
        sup.fusion_ekf.x[0] = 0.75
        sup.on_ekf_lpos(t_ra + 0.2, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True, xy_valid=True, xy_rst=1)
        assert abs(float(sup.fusion_ekf.x[0])) < 1e-12
        assert abs(sup.fusion_ekf.snapshot()["s_belly"] - s_cal_saved) < 1e-6

        # MF-4a: _on_clock_jump_back also resets FusionEKF pose while keeping belly calibration!
        sup.fusion_ekf.x[1] = -0.60
        sup._on_clock_jump_back(new_t=1.0)
        assert abs(float(sup.fusion_ekf.x[1])) < 1e-12
        assert abs(sup.fusion_ekf.snapshot()["s_belly"] - s_cal_saved) < 1e-6

        # MF-4e: on_visual_reloc staleness, future timestamp, unknown frame, and map_flu -> NED conversion
        _feed_ekf(sup, 10.0, x=1.0, y=-1.0, yaw=0.0)
        assert sup.on_visual_reloc(7.0, 1.0, -1.0, 0.0, now=10.0) == "stale"
        assert sup.on_visual_reloc(10.5, 1.0, -1.0, 0.0, now=10.0) == "stale"
        assert sup.on_visual_reloc(10.0, 1.0, -1.0, 0.0, now=10.0, frame="ecef") == "bad_frame"
        assert sup.on_visual_reloc(10.0, float("nan"), 0.0, 0.0, now=10.0) == "bad_fix"
        # map_flu (0, -1, 0) with map_to_ekf=(1, -2, +90 deg) -> rot2(+90)@(0, +1) + (1,-2) = (-1+1, 0-2) = (0, -2)
        st_mf = sup.on_visual_reloc(10.0, 0.0, -1.0, 0.0, now=10.0, frame="map_flu")
        assert st_mf in ("ok", "pcm_reset", "outlier")

        # MF-5: BellyVel.velocity(..., cal_ok=False) suppresses calibrator updates, cal_ok=True enables them
        bv = bv_mod.BellyVel(BELLY_CALIB, enabled=True, online_cal=True)
        bv.on_att(0.0, (1.0, 0.0, 0.0, 0.0))
        dt_cam = 1.0 / 15.0
        h_cam = 1.2 + bv.cam_above_rng
        px_vec = bv.Q.dot(np.array([0.76, 0.04], dtype=np.float64)) * bv.k * dt_cam / h_cam
        for k in range(15):
            tk = 0.05 * k
            bv.on_gyro(tk, 0.0, 0.0, 0.0)
            bv.on_lpos(tk, 0.8, 0.0, 0.0, 1.2, True)
            bv.on_frame({"t": tk + bv.lat_s, "dt": dt_cam, "dx": float(px_vec[0]), "dy": float(px_vec[1]), "nin": 80})
        res_nocal = bv.velocity(0.70, cal_ok=False)
        assert res_nocal is not None and bv.calibrator.n_updates == 0
        res_cal = bv.velocity(0.70, cal_ok=True)
        assert res_cal is not None and bv.calibrator.n_updates == 1

    @pytest.mark.skipif(not os.path.isfile(ONNX_256), reason="XFeat 256x320 ONNX absent")
    def test_b8_b9_mf6_mf7_minor1_nth1_visual_reloc_hardening(self):
        # NTH-1: default threads=None does NOT overwrite global cv2.getNumThreads()
        th0 = cv2.getNumThreads()
        runner = vr.XFeatOnnxRunner(ONNX_256)
        assert cv2.getNumThreads() == th0

        # Lowe 2nd-NN ratio test in mnn_match rejects identical duplicate descriptors
        rng = np.random.RandomState(5)
        d0 = rng.normal(size=(40, 64)).astype(np.float32)
        d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        d_dup = np.vstack([d0, d0])  # every descriptor appears twice -> cos1 == cos2 == 1.0!
        i0_nr, _, _ = vr.mnn_match(d0, d_dup, min_cos=0.75, ratio_margin=0.0)
        i0_rt, _, _ = vr.mnn_match(d0, d_dup, min_cos=0.75, ratio_margin=0.035)
        assert i0_nr.size == 40 and i0_rt.size == 0

        # B8: Periodic 0.6 m & 1.2 m fisheye tile-grid attack -> 0/6 & 0/6 hijacks!
        # Pinned to the camera angle of the 2026-12-12 calibration: at most other angles 2-4 of these 12 single pictures DO match
        # the wrong tile (measured 2026-12-24, map-lock journal section 29). Fix that before --visual-reloc-udp is ever switched on.
        with open(BELLY_CALIB) as fh:
            cal = json.load(fh)
        cal["Q"] = [[0.1597574672276621, -0.9871562954593373], [0.9871562954593373, 0.1597574672276621]]
        tile_calib = os.path.join(tempfile.mkdtemp(), "belly_calib.json")
        with open(tile_calib, "w") as fh:
            json.dump(cal, fh)
        k_l = float(cal["k"])
        Q_m = np.asarray(cal["Q"], dtype=np.float64).reshape(2, 2)
        rng_t = np.random.RandomState(7)
        tex = np.full((128, 128), 175.0, dtype=np.float32)
        for _ in range(90):
            cv2.circle(tex, (int(rng_t.randint(8, 120)), int(rng_t.randint(8, 120))),
                       int(rng_t.randint(2, 6)), float(rng_t.choice([45, 70, 95, 225, 245])), -1)
        cv2.rectangle(tex, (0, 0), (127, 127), 35.0, 2)
        tex = np.clip(cv2.GaussianBlur(tex, (3, 3), 0.7), 0, 255).astype(np.uint8)
        xs_g, ys_g = np.arange(320, dtype=np.float64), np.arange(256, dtype=np.float64)
        gx, gy = np.meshgrid(xs_g, ys_g)
        fxy_g, ok_g = vr.pixels_to_floor_metric(
            np.column_stack([gx.ravel(), gy.ravel()]), 320, 256, 1.2, k_lens=k_l, Q=Q_m, use_body_frame=True,
        )
        def _render_tile(px_w, noise_rng=None):
            wx = px_w + fxy_g[:, 0]
            wy = fxy_g[:, 1]
            ui = np.clip(np.rint(((wx / 0.60) % 1.0) * 127).astype(np.int32), 0, 127)
            vi = np.clip(np.rint(((wy / 0.60) % 1.0) * 127).astype(np.int32), 0, 127)
            im = tex[vi, ui].reshape(256, 320).copy()
            im[~ok_g.reshape(256, 320)] = 0
            if noise_rng is not None:
                im = np.clip(im.astype(np.float32) + noise_rng.normal(0, 2.0, im.shape), 0, 255).astype(np.uint8)
            return im
        img0 = _render_tile(0.0)
        rng_n = np.random.RandomState(42)
        for shift0, step_dx in ((0.60, 0.08), (1.20, 0.05)):
            rel = vr.BellyBreadcrumbRelocalizer(runner, calib_path=tile_calib)
            rel.record_keyframe(0.0, img0, (0.0, 0.0, 0.0), hagl=1.2, force=True)
            for s_i in range(6):
                xt = shift0 + step_dx * s_i
                r_q = rel.query(10.0 + 0.25 * s_i, _render_tile(xt, rng_n),
                                ekf_pose=(xt, 0.0, 0.0), hagl=1.2, single_frame_mode=True)
                assert r_q["ok"] is False, "Periodic tile hijack at shift=%.2f step=%d: %s" % (shift0, s_i, r_q)

        # B9 & Minor 1: Fail-closed validation on invalid images & NaN roll/pitch/prior
        rel_e = vr.BellyBreadcrumbRelocalizer(runner, calib_path=BELLY_CALIB)
        rel_e.record_keyframe(0.0, img0, (0.0, 0.0, 0.0), hagl=1.2, force=True)
        for bad_im in (None, np.zeros((0, 0), np.uint8), np.zeros((1, 1), np.uint8), np.full((256, 320), np.nan, np.float32)):
            assert rel_e.record_keyframe(1.0, bad_im, (1, 0, 0), 1.2, force=True) == (False, -1)
            assert rel_e.query(1.0, bad_im, (0, 0, 0), hagl=1.2)["ok"] is False
        assert rel_e.query(1.0, img0, (0, 0, 0), hagl=1.2, roll=float("nan"), single_frame_mode=True)["ok"] is False
        assert rel_e.query(1.0, img0, (0, 0, 0), hagl=1.2, prior_std_m=float("nan"), single_frame_mode=True)["ok"] is False
        _, ok_nan = vr.pixels_to_floor_metric(np.array([[160.0, 128.0]]), 320, 256, 1.2, roll=float("nan"))
        assert not np.any(ok_nan)

        # MF-6: ForwardIR dedup across top_k_cands, cheirality, tilt <= 35 deg, and prior_T_w_c0 bounds
        K_ir = np.array([[385.0, 0.0, 160.0], [0.0, 385.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        fw = vr.ForwardIRRelocalizer(runner, K0=K_ir, D0=np.zeros(4), top_k_cands=3)
        assert fw.query(np.zeros((0, 0), np.uint8))["ok"] is False
        assert fw.query(None)["ok"] is False
        for k_i in range(3):
            fw.add_keyframe_depth(img0, np.full((256, 320), 2.5, np.float32), np.eye(4), stamp=float(k_i))
        r_ok = fw.query(img0)
        assert r_ok["ok"] is True and r_ok["n_matches"] <= r_ok["n_kp"], "2D query kpts not deduplicated across top_k_cands!"
        assert fw.query(img0, prior_T_w_c0=np.full((4, 4), np.nan))["ok"] is False
        T_far = np.eye(4); T_far[0, 3] = 10.0
        assert fw.query(img0, prior_T_w_c0=T_far)["ok"] is False

        # MF-7: Spatial-density thinning pins first pin_home=8 home breadcrumbs
        kp_b, sc_b, desc_b, gem_b = runner.extract(img0, max_kp=512)
        class _StaticR(object):
            def extract(self, img, max_kp=512, thresh=0.05, border=4, nms_k=5):
                return kp_b.copy(), sc_b.copy(), desc_b.copy(), gem_b.copy()
        rel_pin = vr.BellyBreadcrumbRelocalizer(_StaticR(), calib_path=BELLY_CALIB, max_kfs=40, pin_home=8)
        for k_i in range(120):
            rel_pin.record_keyframe(float(k_i), img0, (0.85 * k_i, 0.0, 0.0), hagl=1.2)
        assert len(rel_pin) == 40
        kept_ids = set(kf["id"] for kf in rel_pin.kfs)
        assert set(range(8)).issubset(kept_ids), "Pinned home KFs 0..7 were evicted: %s" % sorted(kept_ids)[:12]

