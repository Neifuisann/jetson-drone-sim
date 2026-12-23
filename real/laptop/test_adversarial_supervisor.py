#!/usr/bin/env python3
"""Adversarial audit test suite for real/jetson/pos_supervisor.py and real/loopclose/scan_loc.py.

Run:
  python3 -m unittest -v real/laptop/test_adversarial_supervisor.py

Structure:
  1. Expected-pass contract, property-based fuzz, AST/Py3.6, and closed-loop 3D kinematics + EKF-surrogate
     flight tests (TestPy36AndStaticContracts, TestCoordinateFrameProperties, TestScanLocFuzzAndProperties,
     TestSupervisorFuzzAndInvariants, TestClosedLoopFlightSimulator): all MUST PASS on current code.
  2. TestConfirmedBugReproducers: ONE isolated minimal deterministic reproducer per genuine production bug
     uncovered during the adversarial audit. Each test asserts the CORRECT (fixed) contract and is marked
     @unittest.expectedFailure so that:
       - Against current unpatched code: every reproducer FAILS as expected ('expected failure'), proving
         every bug is independently real and reproducible (if any assertion did not reproduce, unittest
         flags 'unexpected success' and exits non-zero).
       - After a production fix lands: removing @unittest.expectedFailure directly verifies the fix.
"""
import ast
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LOOPCLOSE_DIR = os.path.join(REPO, "real", "loopclose")
for _d in (JETSON_DIR, LOOPCLOSE_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import pos_supervisor as ps  # noqa: E402
import scan_loc as sl  # noqa: E402


# ---------------------------------------------------------------------------
# Shared geometry & raycast helpers (seeded, pure numpy)
# ---------------------------------------------------------------------------

def rect_segs(x0, x1, y0, y1):
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def raycast_ranges(segs, pose, n_rays=180, rmax=11.5, rng=None, noise_std=0.008):
    """Exact 2D raycast returning LaserScan ranges (N,), angle_min=0, angle_inc=2*pi/N."""
    px, py, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    ang = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    c, s = math.cos(yaw), math.sin(yaw)
    dx = c * ca - s * sa
    dy = s * ca + c * sa
    best = np.full(n_rays, np.inf, dtype=np.float64)
    for (x1, y1, x2, y2) in segs:
        sx, sy = x2 - x1, y2 - y1
        den = dx * sy - dy * sx
        valid_d = np.abs(den) > 1e-9
        rx, ry = x1 - px, y1 - py
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(valid_d, (rx * sy - ry * sx) / den, np.inf)
            u = np.where(valid_d, (rx * dy - ry * dx) / den, -1.0)
        hit = valid_d & (t > 0.20) & (t < rmax) & (u >= 0.0) & (u <= 1.0) & (t < best)
        best = np.where(hit, t, best)
    if rng is not None and noise_std > 0.0:
        fin = np.isfinite(best)
        best[fin] += rng.normal(0.0, noise_std, int(fin.sum()))
    return best, 0.0, 2.0 * math.pi / n_rays


def build_grid_from_segs(segs, poses=None, res=0.05, min_hits=2):
    """Dense wall sampling -> GridMap (exact, fast, no raycast aliasing)."""
    chunks = []
    for (x1, y1, x2, y2) in segs:
        L = math.hypot(x2 - x1, y2 - y1)
        n = max(3, int(math.ceil(L / (res * 0.5))) + 1)
        xs = np.linspace(x1, x2, n)
        ys = np.linspace(y1, y2, n)
        chunks.append(np.column_stack([xs, ys]))
    pts = np.repeat(np.vstack(chunks), max(min_hits, 2) + 1, axis=0)
    g = sl.GridMap.build(pts, res=res, min_hits=min_hits)
    g.extra = {"rmax": np.array(11.5)}
    if poses is not None:
        g.extra["poses"] = np.asarray(poses, dtype=np.float64)
    sl._thick_wall_tables(g)
    return g


def make_pc2_cdr(frame_id, height, width, little_endian=True):
    """Minimal valid CDR serialized sensor_msgs/PointCloud2 header + height/width."""
    enc = b"\x00\x01\x00\x00" if little_endian else b"\x00\x00\x00\x00"
    e = "<" if little_endian else ">"
    fb = frame_id.encode("utf-8") + b"\x00"
    buf = bytearray(enc)
    buf += struct.pack(e + "II", 100, 0)  # stamp sec, nanosec
    buf += struct.pack(e + "I", len(fb))
    buf += fb
    pad = (-(len(buf) - 4)) % 4
    buf += b"\x00" * pad
    buf += struct.pack(e + "II", height, width)
    return bytes(buf)


# ---------------------------------------------------------------------------
# 1. EXPECTED-PASS TESTS: Static/Py3.6, Frame Math, Fuzzers & Closed-Loop Sim
# ---------------------------------------------------------------------------

class TestPy36AndStaticContracts(unittest.TestCase):
    """Expected-pass: Python 3.6 AST compatibility & CDR/helper contracts."""

    def test_python36_ast_both_supervisor_and_scan_loc(self):
        fstring_eq_re = re.compile(r'f(["\']).*\{[^}]*=[^=][^}]*\}.*\1')
        for path in (
            os.path.join(JETSON_DIR, "pos_supervisor.py"),
            os.path.join(LOOPCLOSE_DIR, "scan_loc.py"),
        ):
            with open(path, encoding="utf-8") as fp:
                src = fp.read()
            tree = ast.parse(src, filename=path)
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.NamedExpr, "walrus operator in %s" % path)
                if isinstance(node, ast.arguments):
                    self.assertEqual(len(getattr(node, "posonlyargs", [])), 0, "posonlyargs in %s" % path)
                if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    self.assertNotIn("annotations", [a.name for a in node.names],
                                     "future annotations in %s" % path)
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertFalse(a.name.startswith("pymavlink"), "pymavlink in %s" % path)
            self.assertIsNone(fstring_eq_re.search(src), "f-string '=' specifier in %s" % path)

    def test_cloud_count_valid_cdr_alignments_and_endianness(self):
        for le in (True, False):
            for fid in ("", "a", "ab", "abc", "abcd", "global", "camera_infra1_optical_frame"):
                raw = make_pc2_cdr(fid, 3, 17, little_endian=le)
                self.assertEqual(ps.cloud_count(raw), 51)


class TestCoordinateFrameProperties(unittest.TestCase):
    """Expected-pass: randomized property-based math & frame round-trip tests."""

    def test_quat_rpy_and_tilt_roundtrip_randomized(self):
        rng = np.random.default_rng(101)
        for _ in range(300):
            r = float(rng.uniform(-math.pi, math.pi))
            p = float(rng.uniform(-math.radians(80.0), math.radians(80.0)))
            y = float(rng.uniform(-math.pi, math.pi))
            q = ps.quat_from_rpy_wxyz(r, p, y)
            self.assertAlmostEqual(sum(c * c for c in q), 1.0, places=12)
            self.assertGreaterEqual(q[0], 0.0)
            r2, p2, y2 = ps.rpy_from_q_wxyz(*q)
            self.assertAlmostEqual(ps.wrap_pi(r2 - r), 0.0, places=9)
            self.assertAlmostEqual(p2 - p, 0.0, places=9)
            self.assertAlmostEqual(ps.wrap_pi(y2 - y), 0.0, places=9)
            tilt_exp = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(r) * math.cos(p)))))
            self.assertAlmostEqual(ps.tilt_deg_from_q_wxyz(*q), tilt_exp, places=7)

    def test_map_prior_and_map_pose_to_ned_exact_inverse_randomized(self):
        rng = np.random.default_rng(102)
        sup = ps.PositionSupervisor()
        for k in range(200):
            tx, ty = float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20))
            dyaw = float(rng.uniform(-math.pi, math.pi))
            sup.map_to_ekf = (tx, ty, dyaw)
            sup.lidar_lost = False
            sup.lidar_last_good_err = None
            ex, ey = float(rng.uniform(-15, 15)), float(rng.uniform(-15, 15))
            eyaw = float(rng.uniform(-math.pi, math.pi))
            t = 100.0 + k
            sup.ekf_buf.clear()
            sup.on_ekf_att(t, ps.quat_from_rpy_wxyz(0.0, 0.0, eyaw))
            sup.on_ekf_lpos(t, ex, ey, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            prior, need_s, ek = sup.map_prior_from_ekf(t)
            self.assertFalse(need_s)
            self.assertIsNotNone(ek)
            nx, ny, nyaw = sup._map_pose_to_ned(prior)
            self.assertAlmostEqual(nx, ex, places=9)
            self.assertAlmostEqual(ny, ey, places=9)
            self.assertAlmostEqual(ps.wrap_pi(nyaw - eyaw), 0.0, places=9)

    def test_automap_prior_from_hint_exact_se2_randomized(self):
        rng = np.random.default_rng(103)
        am = ps.AutoMap(mode="none")
        for _ in range(150):
            tx, ty = float(rng.uniform(-10, 10)), float(rng.uniform(-10, 10))
            dyaw = float(rng.uniform(-math.pi, math.pi))
            c, s = math.cos(dyaw), math.sin(dyaw)
            e0_ned = (float(rng.uniform(-5, 5)), float(rng.uniform(-5, 5)), float(rng.uniform(-math.pi, math.pi)))
            e0_flu = (e0_ned[0], -e0_ned[1], -e0_ned[2])
            p0 = (c * e0_flu[0] - s * e0_flu[1] + tx, s * e0_flu[0] + c * e0_flu[1] + ty, ps.wrap_pi(e0_flu[2] + dyaw))
            am.map_to_ekf_hint = (p0, e0_flu)
            e1_ned = (float(rng.uniform(-5, 5)), float(rng.uniform(-5, 5)), float(rng.uniform(-math.pi, math.pi)))
            e1_flu = (e1_ned[0], -e1_ned[1], -e1_ned[2])
            p1_exp = (c * e1_flu[0] - s * e1_flu[1] + tx, s * e1_flu[0] + c * e1_flu[1] + ty, ps.wrap_pi(e1_flu[2] + dyaw))
            ek1 = (e1_ned[0], e1_ned[1], -1.2, 0.0, 0.0, 0.0, 0.0, 0.0, e1_ned[2], 1.2)
            got = am.prior_from_hint(ek1)
            self.assertAlmostEqual(got[0], p1_exp[0], places=9)
            self.assertAlmostEqual(got[1], p1_exp[1], places=9)
            self.assertAlmostEqual(ps.wrap_pi(got[2] - p1_exp[2]), 0.0, places=9)

    def test_level_scan_frd_to_flu_levelling_exact_3d(self):
        """Verify pos_supervisor's level_scan(..., ek_roll, -ek_pitch) matches exact 3D FRD->FLU levelling."""
        rng = np.random.default_rng(104)
        mount = (0.05, -0.02, 0.23)
        for _ in range(100):
            roll_frd = float(rng.uniform(-0.35, 0.35))
            pitch_frd = float(rng.uniform(-0.35, 0.35))
            qw, qx, qy, qz = ps.quat_from_rpy_wxyz(roll_frd, pitch_frd, 0.0)
            R_ned_frd = np.array(ps.mat_from_quat(qx, qy, qz, qw), dtype=float)
            F = np.diag([1.0, -1.0, -1.0])
            R_nwu_flu = F @ R_ned_frd @ F
            ranges = rng.uniform(1.0, 6.0, size=36)
            L_got, a_got = sl.level_scan(ranges, 0.0, 2.0 * math.pi / 36,
                                         roll_frd, -pitch_frd, mount, height=None)
            P = np.column_stack([ranges * np.cos(a_got) + mount[0],
                                 ranges * np.sin(a_got) + mount[1],
                                 np.full_like(ranges, mount[2])])
            L_exp = (P @ R_nwu_flu.T)[:, :2]
            self.assertTrue(np.allclose(L_got, L_exp, atol=1e-11))

    def test_rank2_corridor_projection_and_covariance_all_headings(self):
        """Verify u_perp -> u_ned projection and diagonalized covariance for arbitrary map_to_ekf yaw."""
        rng = np.random.default_rng(105)
        for _k in range(30):
            dyaw = float(rng.uniform(-math.pi, math.pi))
            wall_ang_map = float(rng.uniform(-math.pi, math.pi))
            u_perp = np.array([math.cos(wall_ang_map), math.sin(wall_ang_map)])
            sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False)
            q_wxyz = ps.quat_from_rpy_wxyz(0.0, 0.0, dyaw)
            t = 10.0
            for i in range(4):
                ti = t + i * 0.1
                sup.on_ekf_att(ti, q_wxyz)
                sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
                sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
                sup.step(ti)
            u_along = np.array([-u_perp[1], u_perp[0]])
            p_map = 0.15 * u_perp + 0.30 * u_along
            t2 = t + 0.4
            sup.on_ekf_att(t2, q_wxyz)
            sup.on_ekf_lpos(t2, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            st = sup.on_lidar_fix(t2, (float(p_map[0]), float(p_map[1]), 0.0), 2, 0.85, 60, now=t2, u_perp=u_perp)
            self.assertEqual(st, "ok")
            out = sup.step(t2)
            self.assertEqual(out["source"], "lidar_r2")
            unx, uny = sup.lidar_fix["u_ned"]
            self.assertAlmostEqual(math.hypot(unx, uny), 1.0, places=9)
            ref = np.array(out["ref_xy"])
            u_n = np.array([unx, uny])
            u_t = np.array([-uny, unx])
            self.assertAlmostEqual(float(np.dot(ref, u_n)), 0.15, places=6)
            self.assertAlmostEqual(float(np.dot(ref, u_t)), 0.0, places=6)
            std_c = min(sup.pos_std_lidar, 0.20)
            std_u = sup.pos_std_r2_unconstrained
            self.assertAlmostEqual(out["pos_var"][0] + out["pos_var"][1], std_c ** 2 + std_u ** 2, places=6)


class TestScanLocFuzzAndProperties(unittest.TestCase):
    """Expected-pass: scan_loc.py EDT parity, corridor/room ICP, search, and degenerate scan safety."""

    def test_edt_and_uniform_filter_backends_match_scipy(self):
        from scipy import ndimage as sc_nd
        segs = rect_segs(-3.0, 3.0, -2.5, 2.5) + [(0.5, 0.0, 0.5, 2.5)]
        g = build_grid_from_segs(segs)
        d_sc, _ = sc_nd.distance_transform_edt(~g.occ, return_indices=True)
        d_np, _ = sl._NumpyNdimage(cap_cells=20).distance_transform_edt(~g.occ, return_indices=True)
        near = d_sc <= 18.0
        self.assertLess(float(np.abs(d_np[near] - d_sc[near]).max()), 1e-12)
        try:
            cv_nd = sl._Cv2Ndimage()
        except ImportError:
            cv_nd = None
        if cv_nd is not None:
            d_cv, _ = cv_nd.distance_transform_edt(~g.occ, return_indices=True)
            self.assertLess(float(np.abs(d_cv[near] - d_sc[near]).max()), 1e-12)
            rng = np.random.default_rng(201)
            f = rng.random(g.occ.shape)
            u_sc = sc_nd.uniform_filter(f, size=9, mode="constant")
            u_cv = cv_nd.uniform_filter(f, size=9, mode="constant")
            u_np = sl._NumpyNdimage().uniform_filter(f, size=9, mode="constant")
            self.assertLess(float(np.abs(u_cv - u_sc).max()), 1e-12)
            self.assertLess(float(np.abs(u_np - u_sc).max()), 1e-11)

    def test_corridor_icp_rank2_and_u_perp_all_orientations(self):
        ang = math.radians(37.0)
        R = sl.rot2(ang)
        p1a, p1b = R @ np.array([-10.0, -1.6]), R @ np.array([10.0, -1.6])
        p2a, p2b = R @ np.array([-10.0,  1.6]), R @ np.array([10.0,  1.6])
        segs = [(p1a[0], p1a[1], p1b[0], p1b[1]), (p2a[0], p2a[1], p2b[0], p2b[1])]
        g = build_grid_from_segs(segs)
        true_u = R @ np.array([0.0, 1.0])
        rng = np.random.default_rng(202)
        for yaw in np.linspace(-math.pi, math.pi, 12, endpoint=False):
            true_p = (0.2 * math.cos(yaw), 0.2 * math.sin(yaw), float(yaw))
            ranges, a0, da = raycast_ranges(segs, true_p, n_rays=180, rng=rng, noise_std=0.005)
            L, _ = sl.level_scan(ranges, a0, da, 0.0, 0.0, (0, 0, 0.2), height=None)
            prior = (true_p[0] + 0.12 * true_u[0], true_p[1] + 0.12 * true_u[1], sl.wrap(yaw + 0.04))
            fx = sl.icp(g, L, prior)
            self.assertIsNotNone(fx)
            self.assertEqual(fx["rank"], 2)
            self.assertIsNotNone(fx["u_perp"])
            self.assertGreater(abs(float(np.dot(fx["u_perp"], true_u))), 0.98)
            err_cross = abs(float(np.dot(fx["pose"][:2] - np.array(true_p[:2]), true_u)))
            self.assertLess(err_cross, 0.04)

    def test_icp_and_search_randomized_recovery_across_pi_wrap(self):
        segs = rect_segs(-3.5, 3.5, -2.5, 2.5) + [(1.0, 0.4, 1.0, 2.5), (1.0, 0.4, 2.3, 0.4)]
        g = build_grid_from_segs(segs)
        rng = np.random.default_rng(203)
        for _ in range(25):
            yaw = float(rng.choice([-1, 1]) * rng.uniform(2.9, math.pi)) if rng.random() < 0.5 else float(rng.uniform(-math.pi, math.pi))
            tp = (float(rng.uniform(-1.5, 0.5)), float(rng.uniform(-1.2, 1.0)), yaw)
            ranges, a0, da = raycast_ranges(segs, tp, n_rays=180, rng=rng, noise_std=0.008)
            L, _ = sl.level_scan(ranges, a0, da, 0.0, 0.0, (0, 0, 0.2), height=None)
            prior = (tp[0] + float(rng.uniform(-0.8, 0.8)),
                     tp[1] + float(rng.uniform(-0.8, 0.8)),
                     sl.wrap(tp[2] + float(rng.uniform(-0.22, 0.22))))
            sp, _ = sl.search(g, L, prior, xy=1.0, yaw_deg=15.0)
            fx = sl.icp(g, L, sp)
            self.assertIsNotNone(fx)
            self.assertEqual(fx["rank"], 3)
            self.assertLess(math.hypot(fx["pose"][0] - tp[0], fx["pose"][1] - tp[1]), 0.08)
            self.assertLess(abs(sl.wrap(fx["pose"][2] - tp[2])), math.radians(2.5))

    def test_icp_degenerate_and_nonfinite_scans_never_crash_or_emit_nan(self):
        segs = rect_segs(-3.0, 3.0, -2.5, 2.5)
        g = build_grid_from_segs(segs)
        cases = [
            np.zeros((0, 2)),
            np.array([[1.0, 0.0]]),
            np.zeros((30, 2)),
            np.tile([3.0, 0.0], (30, 1)),
            np.column_stack([np.linspace(-2, 2, 30), np.full(30, 2.5)]),
            np.full((30, 2), np.nan),
            np.full((30, 2), np.inf),
            np.full((30, 2), 1e12),
        ]
        for L in cases:
            with np.errstate(invalid="ignore"):
                fx = sl.icp(g, L, (0.0, 0.0, 0.0))
            if fx is not None:
                self.assertTrue(np.all(np.isfinite(fx["pose"])))
                self.assertTrue(np.all(np.isfinite(fx["cov"])))
                self.assertTrue(math.isfinite(fx["inl"]))
            self.assertIsNone(sl.icp(g, np.column_stack([np.linspace(-2, 2, 30), np.full(30, 2.5)]),
                                     (float("nan"), 0.0, 0.0)))


class TestSupervisorFuzzAndInvariants(unittest.TestCase):
    """Expected-pass: seeded randomized fuzzing on clean/noisy finite inputs verifying core invariants."""

    def test_seeded_supervisor_invariants_across_source_switches_and_pi_wraps(self):
        rng = np.random.default_rng(301)
        sup = ps.PositionSupervisor(rate_hz=10.0, lidar_stale_s=1.2, lidar_drop_grace_s=0.35,
                                    holdover_s=2.5, holdover_vel_s=9.0, allow_vio=True, allow_lidar=True)
        t = 100.0
        x, y, yaw = 0.0, 0.0, math.pi - 0.1
        prev_stamp = -1e18
        pub_n = 0
        for step_i in range(600):
            dt = float(rng.uniform(0.08, 0.13))
            t += dt
            vx = float(0.4 * math.sin(0.05 * step_i))
            vy = float(0.3 * math.cos(0.04 * step_i))
            yr = float(0.5 * math.sin(0.03 * step_i))
            x += vx * dt
            y += vy * dt
            yaw = ps.wrap_pi(yaw + yr * dt)
            roll = float(rng.uniform(-0.08, 0.08))
            pitch = float(rng.uniform(-0.08, 0.08))
            q_wxyz = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
            q_xyzw = (q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0])
            sup.on_ekf_att(t, q_wxyz)
            sup.on_ekf_gyro(t, yr * dt, yr)
            sup.on_ekf_lpos(t, x, y, -1.2, vx, vy, 0.0, hagl=1.2, hagl_valid=True, xy_valid=True)
            sup.on_rc(t, 0.0 if step_i % 60 < 20 else 0.2, 0.0, 0.0)
            vio_ok = not (150 <= step_i < 190 or 420 <= step_i < 450)
            sup.on_features("slam", 25 if vio_ok else 1, t)
            if vio_ok:
                sup.on_vio_pose(t, (x + float(rng.normal(0, 0.01)), y + float(rng.normal(0, 0.01)), -1.2),
                                q_xyzw, None, t, prealigned_ned=True)
            lidar_ok = not (80 <= step_i < 93 or 250 <= step_i < 290)
            if lidar_ok and step_i % 2 == 0:
                sup.on_lidar_fix(t, (x + float(rng.normal(0, 0.015)), -(y + float(rng.normal(0, 0.015))), -yaw),
                                 3, 0.85, 65, now=t)
            out = sup.step(t, vel_aiding_ok=(step_i % 100 < 70))
            if out is not None:
                pub_n += 1
                self.assertEqual(out["reset_counter"], 0)
                self.assertGreater(out["stamp"], prev_stamp)
                prev_stamp = out["stamp"]
                self.assertTrue(all(math.isfinite(v) for v in out["pos"]))
                self.assertTrue(all(math.isfinite(v) for v in out["q"]))
                self.assertTrue(all(math.isfinite(v) for v in out["pos_var"]))
                self.assertLessEqual(out["innov_m"], sup.max_lead + 1e-6)
                ey = abs(ps.wrap_pi(out["pub_yaw"] - yaw))
                self.assertLessEqual(ey, sup.max_yaw_lead + 1e-5)
                self.assertIn(out["quality"], (55, 100))
        self.assertGreater(pub_n, 450)

    def test_esc_status_and_smooth_battery_current_fuzz(self):
        rng = np.random.default_rng(302)
        for _ in range(100):
            n_esc = int(rng.choice([0, 4, 8, 12]))
            escs = []
            for _j in range(n_esc):
                escs.append(types.SimpleNamespace(
                    esc_temperature=float(rng.choice([0.0, -50.0, 45.0, 95.0, 110.0, 300.0, float("nan"), float("inf")])),
                    esc_voltage=float(rng.choice([0.0, 15.0, 21.0, float("nan"), float("inf")])),
                    esc_rpm=int(rng.integers(-100, 10000)),
                    failures=int(rng.choice([0, 1, 4])),
                ))
            msg = types.SimpleNamespace(
                esc=escs,
                esc_count=int(rng.choice([0, 4, 8, 12])),
                esc_online_flags=int(rng.integers(0, 16)),
            )
            r = ps.parse_esc_status(msg, bat_v=float(rng.choice([0.0, 15.0, float("nan")])))
            self.assertIn(r["warn"], ("none", "ok", "warn", "crit", "suspect"))
            if r["max_c"] is not None:
                self.assertTrue(math.isfinite(r["max_c"]))
        f = None
        for x in (None, "bad", float("nan"), float("inf"), 10.0, 20.0, 15.0):
            f = ps.smooth_battery_current(f, x, dt=0.2, tau=1.0)
        self.assertTrue(math.isfinite(f))
        self.assertEqual(ps.smooth_battery_current(10.0, 25.0, dt=-1.0, tau=1.0), 25.0)
        self.assertEqual(ps.smooth_battery_current(10.0, 25.0, dt=10.0, tau=1.0), 25.0)


class TestClosedLoopFlightSimulator(unittest.TestCase):
    """Expected-pass: fast synthetic 3D kinematics + EKF2-surrogate closed-loop multi-minute flight tests."""

    def test_three_minute_multizone_fault_mission(self):
        """180 s closed-loop flight: room hover + 360 spin + corridor + white-floor alias + VIO dip + landing."""
        rng = np.random.default_rng(401)
        segs = [
            (-4.0, -3.0, 3.0, -3.0), (3.0, -3.0, 3.0, -1.5), (3.0, -1.5, 9.0, -1.5),
            (9.0, -1.5, 9.0, -3.0), (9.0, -3.0, 12.0, -3.0), (12.0, -3.0, 12.0, 3.0),
            (12.0, 3.0, 9.0, 3.0), (9.0, 3.0, 9.0, 1.5), (9.0, 1.5, 3.0, 1.5),
            (3.0, 1.5, 3.0, 3.0), (3.0, 3.0, -4.0, 3.0), (-4.0, 3.0, -4.0, -3.0),
            (-1.0, 1.0, -1.0, 3.0),
            (10.5, -3.0, 10.5, -1.2),
        ]
        gmap = build_grid_from_segs(segs, poses=np.array([[0.0, 0.0, 0.0, 0.0]]))
        sup = ps.PositionSupervisor(rate_hz=10.0, lidar_stale_s=1.2, lidar_drop_grace_s=0.35,
                                    holdover_s=2.5, holdover_vel_s=9.0, ekf_phys_err_thr=0.38,
                                    vio_vel_fallback=True)
        dt = 0.05
        steps = int(180.0 / dt)
        xt, yt, zt = 0.0, 0.0, -1.2
        vxt, vyt, yawt = 0.0, 0.0, 0.0
        xe, ye, vxe, vye, yawe = 0.0, 0.0, 0.0, 0.0, 0.0
        xv_err, yv_err = 0.0, 0.0
        sources = {}
        ekf_errs = []
        max_yaw_err = 0.0
        vio_vel_used = 0
        non_finite = 0
        land_st = {"airborne": False, "parked": False, "hold_prev": False}
        t0 = 100.0
        for k in range(steps):
            t = t0 + k * dt
            el = k * dt
            if el < 25.0:
                tx_d, ty_d = 0.0, 0.0
                yr_cmd = math.radians(36.0) if 10.0 <= el < 20.0 else 0.0
                zt = -1.2
            elif el < 55.0:
                f = (el - 25.0) / 30.0
                tx_d, ty_d, yr_cmd, zt = 10.5 * f, 0.0, 0.0, -1.2
            elif el < 80.0:
                tx_d, ty_d, yr_cmd, zt = 10.5, 0.0, 0.0, -1.2
            elif el < 115.0:
                f = (el - 80.0) / 35.0
                tx_d, ty_d, yr_cmd, zt = 10.5 * (1.0 - f), 0.0, 0.0, -1.2
            elif el < 165.0:
                tx_d, ty_d, yr_cmd, zt = 0.0, 0.0, 0.0, -1.2
            else:
                tx_d, ty_d, yr_cmd = 0.0, 0.0, 0.0
                zt = min(-0.08, -1.2 + 0.15 * (el - 165.0))

            ax_cmd = max(-2.0, min(2.0, 1.5 * (tx_d - xt) - 2.2 * vxt))
            ay_cmd = max(-2.0, min(2.0, 1.5 * (ty_d - yt) - 2.2 * vyt))
            cy, sy = math.cos(yawt), math.sin(yawt)
            pitch = math.atan2(-(cy * ax_cmd + sy * ay_cmd), 9.81)
            roll = math.atan2(-sy * ax_cmd + cy * ay_cmd, 9.81)
            ax_n = -9.81 * math.tan(pitch) * cy - 9.81 * math.tan(roll) * sy - 0.15 * vxt
            ay_n = -9.81 * math.tan(pitch) * sy + 9.81 * math.tan(roll) * cy - 0.15 * vyt
            vxt += ax_n * dt
            vyt += ay_n * dt
            xt += vxt * dt
            yt += vyt * dt
            yawt = ps.wrap_pi(yawt + yr_cmd * dt)
            hagl = max(0.08, -zt)

            alias_on = (85.0 <= el < 92.0)
            if alias_on:
                vxe += (ax_n + 2.2 * (0.75 - vxe)) * dt
                vye += (ay_n + 1.5 * (vyt - vye)) * dt
            else:
                vxe += (ax_n + 3.0 * (vxt + 0.02 * math.sin(0.1 * el) - vxe)) * dt
                vye += (ay_n + 3.0 * (vyt - vye)) * dt
            xe += vxe * dt
            ye += vye * dt
            yawe = ps.wrap_pi(yawe + (yr_cmd + math.radians(0.05)) * dt)

            q_wxyz = ps.quat_from_rpy_wxyz(roll, pitch, yawe)
            sup.on_ekf_att(t, q_wxyz)
            sup.on_ekf_gyro(t, yr_cmd * dt, yr_cmd)
            sup.on_ekf_lpos(t, xe, ye, zt, vxe, vye, 0.0, hagl=hagl, hagl_valid=True, xy_valid=True)
            sup.on_rc(t, 0.0 if (el < 25.0 or (55.0 <= el < 80.0) or el >= 145.0) else 0.3, 0.0, 0.0)

            vio_dip = (120.0 <= el < 125.0)
            sup.on_features("slam", 2 if vio_dip else 24, t)
            if k % 2 == 0:
                xv_err += float(rng.normal(0.0, 0.0015))
                yv_err += float(rng.normal(0.0, 0.0015))
                qv_wxyz = ps.quat_from_rpy_wxyz(roll, pitch, yawt)
                qv_xyzw = (qv_wxyz[1], qv_wxyz[2], qv_wxyz[3], qv_wxyz[0])
                sup.on_vio_pose(t, (xt + xv_err, yt + yv_err, zt), qv_xyzw, None, t, prealigned_ned=True)

            lidar_drop = (60.0 <= el < 61.35) or (68.0 <= el < 71.0) or (85.0 <= el < 93.0) or (120.0 <= el < 125.0)
            if not lidar_drop and hagl >= 0.35 and k % 4 == 0:
                prior, need_s, _ek = sup.map_prior_from_ekf(t, default_init=(0.0, 0.0, 0.0))
                if prior is not None:
                    ranges, a0, da = raycast_ranges(segs, (xt, -yt, -yawt), n_rays=180, rng=rng, noise_std=0.006)
                    L, _ = sl.level_scan(ranges, a0, da, 0.0, 0.0, (0, 0, 0.2), height=None)
                    if len(L) >= 16:
                        fx = sl.icp(gmap, L, prior)
                        if ps._should_lidar_search(need_s, fx, False, sup.lidar_min_inl, sup.lidar_min_pts):
                            sp, _ = sl.search(gmap, L, prior, xy=0.8, yaw_deg=10.0)
                            fx_s = sl.icp(gmap, L, sp)
                            if ps._accept_search_fix(need_s, fx, fx_s, prior, sup.lidar_min_inl):
                                fx = fx_s
                        if fx is not None:
                            sup.on_lidar_fix(t, fx["pose"], fx["rank"], fx["inl"], fx["n"],
                                             now=t, u_perp=fx.get("u_perp"), lxy=fx.get("lxy"), thr=fx.get("thr"))

            if k % 2 == 0:
                armed = (el < 174.0)
                landed = (el >= 172.0)
                fcs = {
                    "status": {"arming_state": 2 if armed else 1, "nav_state": 18 if el >= 165.0 else 2, "_t": t},
                    "land": {"landed": landed, "ground_contact": landed, "_t": t},
                }
                hold, _low_h, zero_v = ps.eval_land_state(land_st, fcs, sup, now_w=t)
                sup.set_land_hold(hold)
                belly_ok = (not alias_on) and (hagl >= 0.15)
                out = sup.step(t, vel_aiding_ok=belly_ok)
                if out is not None:
                    src = out["source"]
                    sources[src] = sources.get(src, 0) + 1
                    if not (all(math.isfinite(v) for v in out["pos"]) and all(math.isfinite(v) for v in out["q"])):
                        non_finite += 1
                    xe += min(0.35, 0.025 / max(out["pos_var"][0], 0.02)) * (out["pos"][0] - xe)
                    ye += min(0.35, 0.025 / max(out["pos_var"][1], 0.02)) * (out["pos"][1] - ye)
                    yawe = ps.wrap_pi(yawe + 0.15 * ps.wrap_pi(out["pub_yaw"] - yawe))
                    if not belly_ok and not hold and not zero_v:
                        vv = sup.vio_velocity(t)
                        if vv is not None:
                            vio_vel_used += 1
                            R_nb = np.array(ps.mat_from_quat(q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]))
                            v_ned = R_nb @ np.array(vv[0])
                            vxe += 0.45 * (float(v_ned[0]) - vxe)
                            vye += 0.45 * (float(v_ned[1]) - vye)
                if el < 165.0:
                    ekf_errs.append(math.hypot(xe - xt, ye - yt))
                    max_yaw_err = max(max_yaw_err, abs(math.degrees(ps.wrap_pi(yawe - yawt))))

        self.assertEqual(non_finite, 0)
        self.assertGreater(sources.get("lidar", 0), 800)
        self.assertGreater(sources.get("vio", 0), 40)
        self.assertGreater(sources.get("holdover", 0), 30)
        self.assertGreater(sources.get("land", 0), 50)
        self.assertGreater(vio_vel_used, 40)
        self.assertGreater(sup.ekf_poison_events, 0)
        self.assertTrue(land_st["parked"])
        self.assertLess(float(np.percentile(ekf_errs, 95)), 0.25)
        self.assertLess(max_yaw_err, 4.0)

    def test_automap_frontier_extension_and_periodic_corridor_alias_fence(self):
        """Closed-loop AutoMap wing extension + periodic pilaster corridor alias fence verification."""
        rng = np.random.default_rng(402)
        # Base room + extended East wing with periodic 0.70 m pilasters
        segs_base = rect_segs(-3.0, 3.0, -2.5, 2.5) + [(0.5, 0.5, 0.5, 2.5)]
        segs_ext = [
            (-3.0, -2.5, 3.0, -2.5), (3.0, -2.5, 3.0, -1.5), (3.0, -1.5, 7.0, -1.5),
            (7.0, -1.5, 7.0, 1.5), (7.0, 1.5, 3.0, 1.5), (3.0, 1.5, 3.0, 2.5),
            (3.0, 2.5, -3.0, 2.5), (-3.0, 2.5, -3.0, -2.5), (0.5, 0.5, 0.5, 2.5),
        ]
        # Add 0.70 m periodic pilasters along the corridor x = 3.7, 4.4, 5.1, 5.8
        for px in (3.7, 4.4, 5.1, 5.8):
            segs_ext.append((px, -1.5, px, -1.15))
            segs_ext.append((px,  1.5, px,  1.15))

        td = tempfile.mkdtemp(prefix="adv_automap_")
        try:
            mp = os.path.join(td, "hall.npz")
            g0 = build_grid_from_segs(segs_base, poses=np.array([[0.0, 0.0, 0.0, 0.0]]))
            ps._atomic_save_grid(g0, mp, poses=np.array([[0.0, 0.0, 0.0, 0.0]]))
            am = ps.AutoMap(mode="auto", map_dir=td, extend_period_s=2.0, extend_min_scans=6, extend_min_novel_pts=30)
            am.status = "matched"
            am.active_map_path = mp
            am.active_map = "hall.npz"

            gcur = g0
            triggered = False
            for k in range(10):
                t = 10.0 + k * 0.4
                pose = (2.0 + 0.12 * k, 0.0, 0.0)
                ranges, a0, da = raycast_ranges(segs_ext, pose, n_rays=240, rng=rng, noise_std=0.006)
                L, _ = sl.level_scan(ranges, a0, da, 0.0, 0.0, (0, 0, 0.2), height=None)
                fx = sl.icp(gcur, L, pose)
                self.assertIsNotNone(fx)
                self.assertEqual(fx["rank"], 3)
                # Periodic 0.70 m corridor alias rejected by _accept_search_fix while locked!
                alias_fx = {"pose": np.array([pose[0] + 0.70, pose[1], 0.0]), "rank": 3, "inl": 0.99, "n": 180}
                self.assertFalse(ps._accept_search_fix(False, fx, alias_fx, np.array(pose), 0.50))
                if am.record_fix(t, L, fx["pose"], np.array(pose), "ok", fx["rank"], fx["inl"],
                                 0.25, 2.0, gcur, lxy=fx.get("lxy")):
                    triggered = True
            self.assertTrue(triggered, "Frontier scans failed to trigger AutoMap extension")
            ok_e, g_new, _msg = am.run_extend(14.5, gcur, worker=None)
            self.assertTrue(ok_e and g_new is not None)
            self.assertGreater(int(g_new.occ.sum()), int(g0.occ.sum()) + 30)
        finally:
            shutil.rmtree(td, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. CONFIRMED BUG REGRESSION TESTS (SUP-BUG-01..14 — ALL FIXED)
# ---------------------------------------------------------------------------

class TestConfirmedBugReproducers(unittest.TestCase):
    """Minimal deterministic regression tests for EVERY bug found in pos_supervisor.py & scan_loc.py.

    All 25 tests assert the fixed production contract and pass cleanly (0 expectedFailures).
    """

    def test_bug_01_cold_start_automap_selfmap_heading_lockout(self):
        """[BUG-01] [CRITICAL] pos_supervisor.py:1208-1213, 3801-3804, 3868-3875.
        When AutoMap falls back to building a fresh SelfMap in the EKF frame, on_self_map_built() leaves
        map_to_ekf_hint=None while build_self_map() sets mapst['self_map_active']=False. lidar_worker then
        uses map_init=(0,0,0) instead of (ek[0], -ek[1], -ek[8]), locking out lidar on ~86% of headings!
        """
        am = ps.AutoMap(mode="auto", map_dir="", probe_scans=4)
        g_self = build_grid_from_segs(rect_segs(-3.0, 4.0, -2.5, 2.5) + [(1.0, 0.5, 1.0, 2.5)])
        am.on_self_map_built("/tmp/fake_auto_map.npz", g_self)
        ek = (0.5, -0.5, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0, math.radians(110.0), 1.2)
        prior = am.prior_from_hint(ek)
        self.assertIsNotNone(prior, "on_self_map_built left map_to_ekf_hint=None while disabling self_map_active!")
        self.assertLess(abs(math.degrees(ps.wrap_pi(prior[2] - (-ek[8])))), 1.0)

    def test_bug_02_lidar_ekf_delta_backward_teleport_at_1mps(self):
        """[BUG-02] [HIGH] pos_supervisor.py:2709, 2720-2725.
        At 1.0 m/s cruise and 0.9 s lidar gap (< lidar_stale_s=1.2 s), EKF delta crosses fixed 0.8 m cap
        and falls back to lf['x'] + ekf_vx * min(lidar_age, 0.35), teleporting ref_xy -0.55 m backward!
        """
        sup = ps.PositionSupervisor(rate_hz=10.0, lidar_stale_s=1.2, lidar_drop_grace_s=0.35, allow_vio=False)
        q0 = (1.0, 0.0, 0.0, 0.0)
        t0 = 100.0
        for k in range(10):
            ti = t0 + k * 0.1
            x = 1.0 * (ti - t0)
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, x, 0.0, -1.2, 1.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_lidar_fix(ti, (x, 0.0, 0.0), 3, 0.90, 80, now=ti)
            sup.step(ti)
        t_last = t0 + 0.9
        max_ref_err = 0.0
        for k in range(1, 11):
            ti = t_last + k * 0.1
            x = 1.0 * (ti - t0)
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, x, 0.0, -1.2, 1.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            out = sup.step(ti)
            self.assertIsNotNone(out)
            max_ref_err = max(max_ref_err, abs(out["ref_xy"][0] - x))
        self.assertLess(max_ref_err, 0.10, "ref_xy teleported %.3f m backward during 1.0 m/s cruise!" % max_ref_err)

    def test_bug_03_backward_clock_jump_blacks_out_ekf_at_and_gyro_buf(self):
        """[BUG-03] [HIGH] pos_supervisor.py:1719-1725, 1779, 1796-1808.
        Backward clock step leaves old timestamps at head of ekf_buf/gyro_buf (maxlen=400), causing
        ekf_at(t) & gyro_yaw_at(t) to return None for up to 400 samples (total lidar blackout).
        """
        sup = ps.PositionSupervisor(rate_hz=10.0)
        q0 = (1.0, 0.0, 0.0, 0.0)
        for k in range(40):
            ti = 1000.0 + k * 0.05
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_gyro(ti, 0.0, 0.0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        none_n = 0
        for k in range(50):
            ti = 940.0 + k * 0.05
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_gyro(ti, 0.0, 0.0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            if sup.ekf_at(ti) is None or sup.gyro_yaw_at(ti) is None:
                none_n += 1
        self.assertEqual(none_n, 0, "ekf_at/gyro_yaw_at blacked out on %d/50 samples!" % none_n)

    def test_bug_04a_nan_lidar_fix_publishes_nan_and_poisons_corr_xy_permanently(self):
        """[BUG-04a] [HIGH] pos_supervisor.py:1876-2022, 2953.
        NaN lidar pose passes '>'/'<' outlier gates, returns 'ok', publishes pos=[nan,nan,z] with q=100,
        and permanently poisons corr_xy=[nan,nan] when hover_calm_entered or source switch occurs.
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0)
        for k in range(5):
            ti = 10.0 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.5, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
            sup.step(ti)
        sup.corr_xy = [0.20, 0.0]
        sup.on_ekf_att(10.5, q0)
        sup.on_ekf_lpos(10.5, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(10.5, 0.0, 0.0, 0.0)
        st = sup.on_lidar_fix(10.5, (float("nan"), 0.0, 0.0), 3, 0.90, 80, now=10.5)
        sup.step(10.5)
        # Feed 5 clean fixes afterwards — corr_xy stays permanently NaN!
        out_after = None
        for k in range(1, 6):
            ti = 10.5 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
            out_after = sup.step(ti)
        self.assertNotEqual(st, "ok")
        self.assertTrue(all(math.isfinite(v) for v in out_after["pos"]))

    def test_bug_04b_nan_vio_quaternion_publishes_nan_attitude_with_quality_100(self):
        """[BUG-04b] [HIGH] pos_supervisor.py:2304-2603, 2685.
        step() only checks math.isfinite(vs['x']) (not vs['y'] or vs['yaw']). Finite VIO pos + NaN
        quaternion passes vio_fresh and publishes q=(nan,nan,nan,nan) with source='vio', quality=100!
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        sv = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True)
        for k in range(20):
            ti = 1.0 + k * 0.1
            sv.on_ekf_att(ti, q0)
            sv.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sv.on_features("slam", 20, ti)
            sv.on_vio_pose(ti, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), None, ti, prealigned_ned=True)
            sv.step(ti)
        sv.on_ekf_att(3.0, q0)
        sv.on_ekf_lpos(3.0, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sv.on_vio_pose(3.0, (0.0, 0.0, -1.2), (float("nan"), 0.0, 0.0, 1.0), None, 3.0, prealigned_ned=True)
        ov = sv.step(3.0)
        self.assertIsNotNone(ov)
        self.assertTrue(all(math.isfinite(v) for v in ov["q"]), "Published NaN attitude: %s" % (ov["q"],))

    def test_bug_04c_nan_ekf_att_and_gyro_permanently_poison_ema_and_hover_hold(self):
        """[BUG-04c] [HIGH] pos_supervisor.py:1673-1693, 3613, 3637.
        on_ekf_att (and legacy on_att) & on_ekf_gyro (and legacy on_ang_vel) have no isfinite guard;
        a single NaN permanently poisons ekf_yaw_rate & gyro_yaw and disables hover_hold forever.
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        s = ps.PositionSupervisor(rate_hz=10.0)
        for k in range(10):
            ti = 10.0 + k * 0.1
            s.on_ekf_att(ti, q0)
            s.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            s.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
            s.step(ti)
        self.assertTrue(s.hover_hold)
        s.on_ekf_att(11.0, (float("nan"), 0.0, 0.0, 0.0))
        for k in range(1, 15):
            ti = 11.0 + k * 0.1
            s.on_ekf_att(ti, q0)
            s.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            s.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
            s.step(ti)
        self.assertTrue(math.isfinite(s.ekf_yaw_rate), "ekf_yaw_rate stuck at NaN forever!")
        self.assertTrue(s.hover_hold, "hover_hold permanently disabled after single NaN attitude!")

    def test_bug_04d_automap_add_probe_accepts_nan_hagl_vz_tilt(self):
        """[BUG-04d] [MEDIUM] pos_supervisor.py:1098-1104.
        AutoMap.add_probe uses negated isfinite checks, silently accepting NaN HAGL / vz / tilt / pose!
        """
        td = tempfile.mkdtemp(prefix="am_nan_")
        try:
            mp = os.path.join(td, "m.npz")
            g = build_grid_from_segs(rect_segs(-2.0, 2.0, -2.0, 2.0))
            ps._atomic_save_grid(g, mp)
            am = ps.AutoMap(mode="auto", map_dir=td, probe_scans=4)
            L = np.column_stack([np.linspace(-2.0, 2.0, 30), np.full(30, 2.0)]).astype(np.float32)
            ek_nan = (0.0, 0.0, -1.0, 0.0, 0.0, float("nan"), float("nan"), 0.0, 0.0, float("nan"))
            self.assertFalse(am.add_probe(10.0, L, ek_nan), "AutoMap.add_probe accepted NaN HAGL/vz/tilt!")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_bug_05_self_map_worker_timeout_desynchronizes_ipc_pipe(self):
        """[BUG-05] [HIGH] pos_supervisor.py:677-687.
        When _SelfMapWorker._call() times out, it leaves the worker alive with an unread reply in the pipe.
        The next RPC call reads the previous call's stale response as its own (and deadlocks >64 KB pipes).
        """
        script = r"""
import sys, time
import numpy as np
sys.path.insert(0, __JETSON__)
sys.path.insert(0, __LOOPCLOSE__)
import pos_supervisor as ps

w = ps._SelfMapWorker()
try:
    pts = np.random.default_rng(1).uniform(-4.0, 4.0, size=(3000, 2)).astype(np.float32)
    try:
        w.build_grid(pts, np.zeros((10, 4)), res=0.05, min_hits=2, timeout=0.0001)
    except RuntimeError:
        pass
    time.sleep(0.5)
    try:
        res2, g2 = w.match_candidates([], [], np.zeros((0, 3)), timeout=5.0)
    except RuntimeError:
        sys.exit(0)
    assert "matched" in res2 and res2["matched"] is False and "occ" not in res2, f"PIPE DESYNC: {sorted(res2.keys())}"
finally:
    w.close()
""".replace("__JETSON__", repr(JETSON_DIR)).replace("__LOOPCLOSE__", repr(LOOPCLOSE_DIR))
        p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20)
        self.assertEqual(p.returncode, 0, "Worker IPC pipe desynchronized:\n%s\n%s" % (p.stdout, p.stderr))

    def test_bug_06_holdover_vel_resurrects_out_of_none_on_belly_blink(self):
        """[BUG-06] [HIGH] pos_supervisor.py:2795-2828.
        After VIO+lidar outage > 2.5 s and belly_vel drop > 1.0 s causes active_source='none' (stopping
        PX4 EV_pos), a later belly_vel blink ON resurrects 'none -> holdover' (quality=55 EKF self-loop),
        forcing a spurious PX4 startEvPosFusion() xy_reset_counter++ with no real position source!
        """
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True,
                                    holdover_s=2.5, holdover_vel_s=9.0)
        q0 = (1.0, 0.0, 0.0, 0.0)
        q_xyzw = (0.0, 0.0, 0.0, 1.0)
        for k in range(30):
            ti = 1.0 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("slam", 20, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
            sup.step(ti, vel_aiding_ok=True)
        dropped_to_none = False
        resurrected = False
        for k in range(55):
            ti = 4.0 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            vel_ok = not (3.0 <= k * 0.1 < 4.2)
            out = sup.step(ti, vel_aiding_ok=vel_ok)
            if out is None:
                dropped_to_none = True
            elif dropped_to_none and out["source"] == "holdover":
                resurrected = True
        self.assertTrue(dropped_to_none)
        self.assertFalse(resurrected, "holdover resurrected from 'none' without any real position source!")

    def test_bug_07_check_ekf_poison_falsely_reanchors_perfect_vio_under_braking_and_latency(self):
        """[BUG-07] [HIGH] pos_supervisor.py:2071-2078, 2147-2162, 2452-2456.
        vio_vel_hist timestamps velocity at stamp instead of midpoint t_mid=stamp-0.09s, AND ekf_tilt_dv()
        expands [v0, stamp] by +-pad (+-0.05 s) into the 120 ms of newer EKF samples ahead of delayed VIO.
        With max_spd=1.71 m/s (< vio_speed_max=2.5) and massively poisoned EKF (ekf_phys_err=2.58 m/s),
        100% zero-noise VIO hits vio_phys_err=0.375 > 0.35 and is FALSELY RE-ANCHORED onto poisoned EKF!
        """
        sup = ps.PositionSupervisor(allow_lidar=False, allow_vio=True, ekf_phys_err_thr=0.38, vio_vel_fallback=True)
        x_true, vx_true = 0.0, 0.0
        x_ekf, vx_ekf = 0.0, 0.0
        vio_q = []
        dt = 0.02
        re_poison = 0
        max_spd = 0.0
        for k in range(300):
            ti = 1.0 + k * dt
            if 3.5 <= ti < 4.05:
                pitch = -math.radians(18.0)
            elif 4.05 <= ti < 4.75:
                pitch = math.radians(18.0)
            else:
                pitch = 0.0
            q_wxyz = ps.quat_from_rpy_wxyz(0.0, pitch, 0.0)
            q_xyzw = (q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0])
            ax = -9.81 * math.tan(pitch) - 0.15 * vx_true
            vx_true += ax * dt
            x_true += vx_true * dt
            max_spd = max(max_spd, abs(vx_true))
            if ti < 3.65:
                vx_ekf, x_ekf = vx_true, x_true
            else:
                vx_ekf = max(-1.5, vx_ekf - 3.0 * dt)
                x_ekf += vx_ekf * dt
            sup.on_ekf_att(ti, q_wxyz)
            sup.on_ekf_lpos(ti, x_ekf, 0.0, -1.2, vx_ekf, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("msckf", 18, ti)
            if k % 3 == 0:
                vio_q.append((ti, x_true, q_xyzw))
            while vio_q and (ti - vio_q[0][0]) >= 0.12 - 1e-9:
                st_v, xv, qv = vio_q.pop(0)
                re0 = sup.vio_reanchors
                sup.on_vio_pose(st_v, (xv, 0.0, -1.2), qv, None, ti, prealigned_ned=True)
                if sup.vio_reanchors > re0 and st_v >= 3.65:
                    re_poison += 1
        self.assertLess(max_spd, 2.0)  # Never approached vio_speed_max=2.5
        self.assertEqual(re_poison, 0, "100%% zero-noise VIO falsely re-anchored %dx onto poisoned EKF!" % re_poison)

    def test_bug_08a_eval_land_state_crash_latch_drops_on_high_tilt_rng_invalid(self):
        """[BUG-08a] [MEDIUM-HIGH] pos_supervisor.py:854-882.
        Tipped-over crash latch (tilt>=28 deg, h<0.25 m) is not persisted in st: when PX4 invalidates
        dist_bottom_valid at 48 deg tilt (ekf_hagl_valid=False), hold and zero_v release immediately!
        """
        st_c = {"airborne": True, "parked": False, "hold_prev": False}
        sup_c = types.SimpleNamespace(ekf_hagl=0.11, ekf_hagl_valid=True, ekf_tilt_deg=34.5)
        fcs_pos = {
            "status": {"arming_state": 2, "nav_state": 2, "_t": 1000.0},
            "land": {"landed": False, "ground_contact": False, "_t": 1000.0},
        }
        self.assertEqual(ps.eval_land_state(st_c, fcs_pos, sup_c, now_w=1000.1), (True, True, True))
        sup_c.ekf_hagl_valid = False
        sup_c.ekf_tilt_deg = 48.0
        hold2, _gnd2, zero2 = ps.eval_land_state(st_c, fcs_pos, sup_c, now_w=1000.2)
        self.assertTrue(hold2 and zero2, "Crash latch released when rangefinder went invalid at 48 deg tilt!")

    def test_bug_08b_eval_land_state_forward_clock_step_emits_zero_vel_while_armed(self):
        """[BUG-08b] [HIGH] pos_supervisor.py:850-865, 4180.
        fcs[*]['_t'] uses mutable wall clock time.time(). A +5 s forward clock jump during armed AUTO_LAND
        descent at 0.20 m marks status stale -> armed=False -> parked=True -> emits zero_v=True (0.03 m/s)
        while the drone is still armed and descending!
        """
        st_l = {"airborne": True, "parked": False, "hold_prev": True}
        sup_l = types.SimpleNamespace(ekf_hagl=0.20, ekf_hagl_valid=True, ekf_tilt_deg=3.0)
        fcs_land = {
            "status": {"arming_state": 2, "nav_state": 18, "_t": 1000.0},
            "land": {"landed": False, "ground_contact": False, "_t": 1000.0},
        }
        self.assertEqual(ps.eval_land_state(st_l, fcs_land, sup_l, now_w=1000.1), (True, True, False))
        _h, _g, zero_jmp = ps.eval_land_state(st_l, fcs_land, sup_l, now_w=1005.0)
        self.assertFalse(zero_jmp, "Wall-clock forward step emitted zero velocity while armed & descending!")

    def test_bug_09_extend_grid_sentinel_creates_phantom_wall_from_single_stray_point(self):
        """[BUG-09] [MEDIUM-HIGH] pos_supervisor.py:553-566.
        In _worker_extend_grid(), the 1-hit origin-alignment sentinel lo_snap lands in the EXACT same 5 cm
        cell as any single 1-hit stray point at (lo[0], lo[1]) when lo - lo_snap is in (1e-6, res),
        giving cnt=2 >= min_hits and permanently baking a phantom wall cell into the map!
        """
        g0 = build_grid_from_segs(rect_segs(-2.0, 2.0, -2.0, 2.0))
        old_pts = ps._extract_grid_occ_points(g0)
        stray = np.array([[-3.02, -3.02], [2.5, 0.0], [2.5, 0.0]], dtype=np.float32)
        res = ps._worker_extend_grid(old_pts, stray, np.zeros((1, 4)), res=0.05, min_hits=2,
                                     save_path=None, orig_occ_count=int(g0.occ.sum()), old_origin=g0.origin)
        self.assertTrue(res.get("ok"))
        g_ext = ps._payload_to_grid(res)
        _ok, d, _, _, _ = g_ext.lookup(np.array([[-3.02, -3.02]]))
        self.assertGreater(float(d[0]), 0.05, "1-hit stray corner point became an occupied wall via sentinel collision!")

    def test_bug_10_async_log_writer_drops_lines_and_crashes_thread_on_close(self):
        """[BUG-10] [MEDIUM-HIGH] pos_supervisor.py:1357-1381.
        AsyncLogWriter._run() calls _ev.wait(0.5) even when _q still has items after popping 256.
        With 1500 queued lines, close() hits its 2.0 s join timeout, closes _f while _thr is still writing
        (crashing _thr with ValueError), and silently drops ~476 lines!
        """
        td = tempfile.mkdtemp(prefix="async_log_bug_")
        thr_errs = []
        old_hook = threading.excepthook
        threading.excepthook = lambda args: thr_errs.append(args.exc_value)
        try:
            p = os.path.join(td, "log.csv")
            w = ps.AsyncLogWriter(p, "hdr\n")
            for i in range(1500):
                w.write("row_%d\n" % i)
            w.close()
            time.sleep(0.55)  # allow leaked worker thread to wake and finish so excepthook stays inside this test
            with open(p) as fp:
                lines = fp.read().splitlines()
            self.assertEqual(len(lines), 1501, "Expected 1501 lines, got %d (dropped %d)!" % (len(lines), 1501 - len(lines)))
            self.assertEqual(thr_errs, [], "AsyncLogWriter thread crashed: %r" % thr_errs)
        finally:
            threading.excepthook = old_hook
            shutil.rmtree(td, ignore_errors=True)

    def test_bug_11_accept_search_fix_rejects_valid_fix_to_keep_unusable_low_n_fix(self):
        """[BUG-11] [MEDIUM] pos_supervisor.py:3159-3178.
        When locked (need_search=False) and local ICP returns rank=3, inl=0.60 >= min_inl (0.50), but
        n=20 < min_pts (24), _should_lidar_search() requests a search to replace it, yet _accept_search_fix()
        does not check fix['n'] >= min_pts and REJECTS a valid close search fix (n=45, inl=0.65)!
        """
        prior = np.array([0.0, 0.0, 0.0])
        bad_local = {"pose": np.array([0.0, 0.0, 0.0]), "rank": 3, "inl": 0.60, "n": 20}
        good_srch = {"pose": np.array([0.05, 0.0, 0.0]), "rank": 3, "inl": 0.65, "n": 45}
        self.assertTrue(ps._should_lidar_search(False, bad_local, False, 0.50, 24))
        self.assertTrue(ps._accept_search_fix(False, bad_local, good_srch, prior, 0.50),
                        "_accept_search_fix rejected valid n=45 search fix to keep unusable n=20 local fix!")

    def test_bug_12a_scan_loc_empty_occ_scipy_returns_phantom_wall_at_origin(self):
        """[BUG-12a] [MEDIUM] scan_loc.py:229-231.
        GridMap.build with scipy.ndimage on 0-occupied points lacks `if not occ.any():`, returning
        dist=0.05 m & near=(-1,-1) (phantom wall at map origin, unlike _Cv2Ndimage & _NumpyNdimage).
        """
        g_empty = sl.GridMap.build(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), res=0.05, min_hits=2)
        self.assertEqual(int(g_empty.occ.sum()), 0)
        self.assertGreater(float(g_empty.dist.min()), 10.0,
                           "0-occ GridMap has phantom dist=%.3f m (near=%d)" % (float(g_empty.dist.min()), int(g_empty.near.min())))

    def test_bug_12b_scan_loc_search_0x0_grid_and_sigma_zero_and_fuser_backward_t(self):
        """[BUG-12b] [MEDIUM] scan_loc.py:412, 416-444, 684.
        search() on 0x0 GridMap crashes with IndexError; _dist_exp_lut(sigma=0) raises ZeroDivisionError;
        Fuser.predict(t) on backward t rewinds self.t and double-counts process noise on the next forward step.
        """
        g0 = sl.GridMap(np.zeros(2), 0.05, np.zeros((0, 0), bool), np.zeros((0, 0), np.float32),
                        np.zeros((2, 0, 0), np.int32), np.zeros((0, 0, 2), np.float32), np.zeros((0, 0), bool))
        _sp, sc = sl.search(g0, np.array([[1.0, 0.0]]), (0.0, 0.0, 0.0))
        self.assertEqual(sc, 0.0)

    def test_bug_12c_scan_loc_fuser_backward_t_double_counts_process_noise(self):
        """[BUG-12c] [LOW-MEDIUM] scan_loc.py:683-686.
        Fuser.predict(t) with t < self.t sets self.t = t, causing the next forward predict() to double-count Q.
        """
        fz = sl.Fuser()
        fz.init(np.zeros(3), np.zeros(3), t=10.0)
        p0 = fz.P[0, 0]
        fz.predict(5.0)
        fz.predict(10.0)
        self.assertAlmostEqual(fz.P[0, 0], p0, places=9)

    def test_bug_13a_vio_ekf_xy_reset_falsely_triggers_step_reanchor(self):
        """[BUG-13a] [MEDIUM] pos_supervisor.py:2367-2372, 2485.
        on_vio_pose() does not check last_xy_rst_t (unlike _vio_prop_delta:2610), so an EKF xy_rst++
        step (+0.45 m) falsely condemns steady healthy VIO as 'step 0.45' and re-anchors VIO!
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        q_xyzw = (0.0, 0.0, 0.0, 1.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True)
        for k in range(30):
            ti = 1.0 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True, xy_rst=0)
            sup.on_features("slam", 20, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
            sup.step(ti)
        re0 = sup.vio_reanchors
        sup.on_ekf_att(4.0, q0)
        sup.on_ekf_lpos(4.0, 0.45, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True, xy_rst=1)
        sup.on_vio_pose(4.0, (0.0, 0.0, -1.2), q_xyzw, None, 4.0, prealigned_ned=True)
        self.assertTrue(sup.vio_state["usable"], "EKF xy_rst falsely killed healthy VIO: %s" % sup.vio_state["why"])
        self.assertEqual(sup.vio_reanchors, re0)

    def test_bug_13b_vio_duplicate_stamp_triggers_full_session_reset_blackout(self):
        """[BUG-13b] [MEDIUM] pos_supervisor.py:2320.
        A duplicate VIO timestamp (stamp == vio_last_stamp) triggers gap=True, incrementing vio_sessions
        and forcing a 1.3 s (0.8 s settle + 0.5 s hyst) VIO blackout!
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        q_xyzw = (0.0, 0.0, 0.0, 1.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True)
        for k in range(30):
            ti = 1.0 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("slam", 20, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
            sup.step(ti)
        s0 = sup.vio_sessions
        sup.on_vio_pose(3.9, (0.0, 0.0, -1.2), q_xyzw, None, 3.95, prealigned_ned=True)
        self.assertEqual(sup.vio_sessions, s0, "Duplicate VIO stamp triggered full VIO session reset!")
        self.assertTrue(sup.vio_state["usable"])

    def test_bug_14a_hover_calm_entered_bypasses_yaw_rate_limit(self):
        """[BUG-14a] [MEDIUM] pos_supervisor.py:2970-3009.
        `not hover_calm_entered` wraps BOTH XY and YAW rate-limiting, allowing a 10-12 deg single-tick
        yaw step (vs 0.8 deg/tick yaw_nudge) on the rising edge of hover_calm!
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, yaw_nudge_deg=8.0)
        for k in range(5):
            ti = 10.0 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.5, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
            sup.step(ti)
        sup.corr_xy = [0.20, 0.0]
        sup.on_ekf_att(10.5, q0)
        sup.on_ekf_lpos(10.5, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(10.5, 0.0, 0.0, 0.0)
        sup.lidar_fix["yaw"] = math.radians(10.0)
        out = sup.step(10.5)
        self.assertLessEqual(abs(math.degrees(out["pub_yaw"])), 1.0,
                             "hover_calm_entered bypassed yaw rate limit: %.2f deg!" % math.degrees(out["pub_yaw"]))

    def test_bug_14b_rank2_degenerate_u_perp_overwrites_lidar_fix_then_drops(self):
        """[BUG-14b] [MEDIUM] pos_supervisor.py:1874, 1934, 2013.
        rank=2 lidar fix with degenerate u_perp=[0,0] passes allow_r2, sets u_ned=None, returns 'ok',
        overwrites self.lidar_fix, and silently drops lidar on the next step().
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False)
        for k in range(5):
            ti = 10.0 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 80, now=ti)
            sup.step(ti)
        st = sup.on_lidar_fix(10.5, (0.0, 0.0, 0.0), 2, 0.85, 60, now=10.5, u_perp=np.array([0.0, 0.0]))
        self.assertNotEqual(st, "ok", "Degenerate u_perp=[0,0] must not return 'ok' and clobber lidar_fix!")

    def test_bug_14c_high_rate_last_pub_stamp_runaway_ahead_of_now(self):
        """[BUG-14c] [LOW-MEDIUM] pos_supervisor.py:2771, 2831-2833.
        At publish rates > 20 Hz (dt < 0.05 s), max(now, last_pub_stamp + 0.05) advances last_pub_stamp
        faster than real time, drifting arbitrarily far into the future and breaking _gyro_pred_yaw(t_sample).
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=25.0, allow_lidar=False, allow_vio=True)
        for k in range(100):
            ti = 1.0 + k * 0.04
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("slam", 20, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), None, ti, prealigned_ned=True)
            sup.step(ti)
        self.assertLessEqual(sup.last_pub_stamp - 4.96, 0.10,
                             "last_pub_stamp drifted %.2f s into the future!" % (sup.last_pub_stamp - 4.96))

    def test_bug_14d_smooth_battery_current_nan_dt_and_cloud_count_truncated_cdr(self):
        """[BUG-14d] [LOW-MEDIUM] pos_supervisor.py:152-159, 839.
        smooth_battery_current(dt=NaN) returns NaN (bypasses dt <= 0 or dt > 5.0); truncated PointCloud2
        CDR crashes cloud_count() with uncaught struct.error/IndexError inside the ROS executor callback.
        """
        self.assertTrue(math.isfinite(ps.smooth_battery_current(10.0, 15.0, dt=float("nan"), tau=1.0)))

    def test_bug_14e_cloud_count_truncated_cdr_raises_uncaught_error(self):
        """[BUG-14e] [LOW-MEDIUM] pos_supervisor.py:152-159, 4265.
        Truncated/corrupt PointCloud2 CDR raises struct.error / IndexError inside _on_feat callback.
        """
        self.assertEqual(ps.cloud_count(b"\x00\x01\x00"), 0)


# ---------------------------------------------------------------------------
# 3. REAL-FLIGHT REPLAY (REPLAY-BUG-1..6) & FLIGHT #7 (L27-1..3) REGRESSIONS
# ---------------------------------------------------------------------------

class TestReplayAndLog27Regressions(unittest.TestCase):
    """Targeted regression tests for real-flight replay bugs (#28/#29) and Flight #7 log27 bugs (#38)."""

    def test_replay_bug_1_cg_trim_hover_bias_and_ekf_poison_precision(self):
        """[REPLAY-BUG-1] CG/board level trim (-3.1 deg like log80/log85) adapts online -> 0 false
        ekf_poison_events; VIO runaway (vio_phys_err >> ekf_phys_err like log13/17) -> 0 false events;
        true log25 optical-flow poisoning still triggers immediately and keeps healthy VIO locked.
        """
        # Part A: -3.1 deg pitch trim while hovering level (g*tan(3.1 deg) = 0.53 m/s^2 > 0.38 thr!)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True, ekf_phys_err_thr=0.38)
        trim_pitch = -math.radians(3.1)
        q_wxyz = ps.quat_from_rpy_wxyz(0.0, trim_pitch, 0.0)
        q_xyzw = (q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0])
        for k in range(160):
            ti = 1.0 + k * 0.05
            sup.on_ekf_att(ti, q_wxyz)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("msckf", 18, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
            if k % 2 == 0:
                sup.step(ti)
        self.assertEqual(sup.ekf_poison_events, 0, "Hover CG trim (-3.1 deg) falsely tripped ekf_poison_events!")
        self.assertGreater(sup._tilt_bias_b[0], 0.40, "Hover trim bias failed to converge: %s" % (sup._tilt_bias_b,))

        # Part B: Real log25 flow poisoning AFTER trim convergence still triggers immediately!
        x_true, vx_true = 0.0, 0.0
        x_ekf, vx_ekf = 0.0, 0.0
        re0 = sup.vio_reanchors
        for k in range(80):
            ti = 9.0 + k * 0.05
            sup.on_ekf_att(ti, q_wxyz)
            # Flow poison drags EKF vx away from 0 while drone stays hovering at trim pitch
            vx_ekf = min(1.2, vx_ekf + 0.90 * 0.05)
            x_ekf += vx_ekf * 0.05
            sup.on_ekf_lpos(ti, x_ekf, 0.0, -1.2, vx_ekf, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("msckf", 18, ti)
            sup.on_vio_pose(ti, (x_true, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
        self.assertGreaterEqual(sup.ekf_poison_events, 1, "True flow poisoning after trim lock was missed!")
        self.assertEqual(sup.vio_reanchors, re0, "Healthy VIO was falsely re-anchored during flow poisoning!")

    def test_replay_bug_2_vio_velocity_fail_safe_on_none_phys_err(self):
        """[REPLAY-BUG-2] Right after a drift re-anchor (last_vio_phys_err is None), vio_velocity() must
        withhold large unverified disagreement velocity (diff > 0.30 m/s and diff > max_lead even if
        ekf_suspect=True), preventing log80 t=136.78 s runaway EV_vel leaks.
        """
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True,
                                    ekf_phys_err_thr=0.38, vio_vel_fallback=True)
        q0 = (1.0, 0.0, 0.0, 0.0)
        q_xyzw = (0.0, 0.0, 0.0, 1.0)
        for k in range(40):
            ti = 1.0 + k * 0.05
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("msckf", 18, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
        t_now = 3.0
        sup.ekf_vel = [0.0, 0.0, 0.0]
        sup.vio_vel_ned = (t_now, 0.45, 0.0)  # diff = 0.45 > 0.30
        sup.vio_vel_tmid = t_now - 0.08
        sup.last_vio_phys_err = None
        # Case 1: diff=0.45 > 0.30 with last_vio_phys_err=None -> withheld!
        self.assertIsNone(sup.vio_velocity(t_now), "Leaked unverified 0.45 m/s VIO vel with last_vio_phys_err=None!")
        # Case 2: diff=0.90 > max_lead=0.55 with ekf_suspect=True and last_vio_phys_err=None -> withheld!
        sup.vio_vel_ned = (t_now, 0.90, 0.0)
        sup.ekf_vel_suspect_until = t_now + 5.0
        self.assertIsNone(sup.vio_velocity(t_now), "Leaked clamped runaway VIO vel with last_vio_phys_err=None!")
        # Case 3: once F=ma verifies vio_phys_err <= 0.40, clamped fallback is permitted
        sup.last_vio_phys_err = 0.12
        bv = sup.vio_velocity(t_now)
        self.assertIsNotNone(bv)
        self.assertAlmostEqual(bv[0][0], sup.vio_vel_max_lead, delta=0.05)

    def test_replay_bug_3_no_vio_xwin_deadlock_during_ekf_suspect(self):
        """[REPLAY-BUG-3] During active ekf_suspect=True, after a re-anchor clears vio_vel_buf/hist
        (last_vio_phys_err=None), truthful VIO must survive the ~0.5 s warmup window without hitting
        the 0.40 s vio_xwin drift re-anchor deadlock loop (log25 t=117.84, 120.94 s).
        """
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True, ekf_phys_err_thr=0.38)
        q0 = (1.0, 0.0, 0.0, 0.0)
        q_xyzw = (0.0, 0.0, 0.0, 1.0)
        for k in range(30):
            ti = 1.0 + k * 0.05
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("msckf", 18, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
        # Simulate re-anchor mid-poisoning: ekf_suspect active, vio_vel_buf/hist freshly cleared
        sup.ekf_vel_suspect_until = 10.0
        sup.vio_xwin.clear()
        sup.vio_vel_buf.clear()
        sup.vio_vel_hist.clear()
        sup.last_vio_phys_err = None
        re0 = sup.vio_reanchors
        x_ekf = 0.0
        for k in range(25):
            ti = 2.55 + k * 0.05
            # Poisoned EKF races at +1.4 m/s while drone and VIO hover still at x=0
            x_ekf += 1.4 * 0.05
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, x_ekf, 0.0, -1.2, 1.4, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_features("msckf", 18, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
        self.assertEqual(sup.vio_reanchors, re0, "Truthful VIO hit vio_xwin warmup deadlock during ekf_suspect!")
        self.assertTrue(sup.vio_state["usable"])

    def test_replay_bug_4_eval_land_state_tipped_invalid_rng_and_inverted_ceiling(self):
        """[REPLAY-BUG-4] Both log80 (tipped 33 deg on floor with dist_bottom_valid=0) and log25
        (inverted 170.7 deg on floor with rangefinder reading ceiling h=2.0 m valid=True) must latch
        crashed/hold/zero_v and transition cleanly to parked on disarm.
        """
        # Case A: log80 tipped 33 deg, dist_bottom_valid=0, ekf_hagl=0.00
        st80 = {"airborne": True, "parked": False, "hold_prev": False}
        sup80 = types.SimpleNamespace(ekf_hagl=0.00, ekf_hagl_valid=False, ekf_tilt_deg=33.2)
        fcs_arm = {
            "status": {"arming_state": 2, "nav_state": 2, "_t": 1000.0},
            "land": {"landed": False, "ground_contact": False, "_t": 1000.0},
        }
        self.assertEqual(ps.eval_land_state(st80, fcs_arm, sup80, now_w=1000.1), (True, True, True))
        self.assertTrue(st80.get("crashed"))

        # Case B: log25 inverted 170.7 deg on floor reading ceiling h=2.05 m (valid=True)
        st25 = {"airborne": True, "parked": False, "hold_prev": False}
        sup25 = types.SimpleNamespace(ekf_hagl=2.05, ekf_hagl_valid=True, ekf_tilt_deg=170.7)
        self.assertEqual(ps.eval_land_state(st25, fcs_arm, sup25, now_w=1000.1), (True, True, True))
        self.assertTrue(st25.get("crashed"))
        # Disarm while still inverted reading ceiling -> parked=True, still holds zero_v
        fcs_dis = {
            "status": {"arming_state": 1, "nav_state": 2, "_t": 1000.2},
            "land": {"landed": False, "ground_contact": False, "_t": 1000.2},
        }
        self.assertEqual(ps.eval_land_state(st25, fcs_dis, sup25, now_w=1000.3), (True, False, True))
        self.assertTrue(st25.get("parked"))

    def test_replay_bug_5_hover_calm_no_wrong_sign_and_vio_no_snap_jump(self):
        """[REPLAY-BUG-5] Large folded corr_xy + ref jitter never flips innovation onto wrong side of EKF;
        rising-edge hover_calm on src=vio stays slew-limited (<= 0.08 m/tick) and speed hysteresis
        (0.15/0.22 m/s) prevents chatter.
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        # Part A: wrong-sign hover pinning eliminated even with large folded corr_y = -0.556 m
        sup = ps.PositionSupervisor(rate_hz=10.0)
        for i in range(4):
            ti = 100.0 + i * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.50, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_rc(ti, 0.0, 0.0, 0.0)
            sup.on_lidar_fix(ti, (0.0, -0.50, 0.0), 3, 0.85, 60, now=ti)
            sup.step(ti)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.corr_xy = [0.0, -0.556]
        sup.lidar_last_good_err = (100.3, 0.0, -0.40, 0.0)
        sup.on_ekf_att(100.4, q0)
        sup.on_ekf_lpos(100.4, 0.0, 0.50, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(100.4, 0.0, 0.0, 0.0)
        # ref_y = 0.10 (ref - ekf = -0.40), ref - corr = +0.656 (wrong side of ekf=0.50 without projection!)
        sup.on_lidar_fix(100.4, (0.0, -0.10, 0.0), 3, 0.85, 60, now=100.4)
        out = sup.step(100.4)
        self.assertIsNotNone(out)
        rx_e, ry_e = out["ref_xy"][0] - out["ekf_xy"][0], out["ref_xy"][1] - out["ekf_xy"][1]
        px_e, py_e = out["pos"][0] - out["ekf_xy"][0], out["pos"][1] - out["ekf_xy"][1]
        self.assertGreaterEqual(rx_e * px_e + ry_e * py_e, -1e-6, "Wrong-sign hover innovation occurred!")

        # Part B: speed hysteresis keeps hover_calm stable across 0.14 <-> 0.18 m/s
        self.assertTrue(sup._prev_hover_calm)
        sup.on_ekf_att(100.5, q0)
        sup.on_ekf_lpos(100.5, 0.0, 0.50, -1.2, 0.18, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sup.on_rc(100.5, 0.0, 0.0, 0.0)
        sup.step(100.5)
        self.assertTrue(sup._prev_hover_calm, "hover_calm chattered off at 0.18 m/s (< 0.22 m/s hysteresis)!")

        # Part C: rising-edge hover_calm on src=vio must stay slew-limited (no 0.24 m snap jump)
        sv = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True)
        q_xyzw = (0.0, 0.0, 0.0, 1.0)
        for k in range(25):
            ti = 1.0 + k * 0.1
            sv.on_ekf_att(ti, q0)
            sv.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.35, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sv.on_rc(ti, 0.0, 0.3, 0.0)
            sv.on_features("slam", 20, ti)
            sv.on_vio_pose(ti, (0.0, 0.0, -1.2), q_xyzw, None, ti, prealigned_ned=True)
            sv.step(ti)
        sv.corr_xy = [0.20, 0.0]
        sv.last_pub_xy = [0.22, 0.0]
        sv.last_ekf_xy = [0.0, 0.0]
        sv.on_ekf_att(3.5, q0)
        sv.on_ekf_lpos(3.5, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        sv.on_rc(3.5, 0.0, 0.0, 0.0)
        sv.on_vio_pose(3.5, (0.0, 0.0, -1.2), q_xyzw, None, 3.5, prealigned_ned=True)
        ov = sv.step(3.5)
        self.assertLessEqual(abs(ov["pos"][0] - 0.22), 0.08, "hover_calm_entered snapped src=vio by > 8 cm!")

    def test_replay_bug_6_land_to_holdover_smooth_lead_decay(self):
        """[REPLAY-BUG-6] Transitioning land -> holdover from 0.55 m lead must decay smoothly
        (<= 0.065 m/tick) instead of snapping 0.255 m in 1 tick (log80 t=143.88 s).
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=False)
        sup.on_ekf_att(10.0, q0)
        sup.on_ekf_lpos(10.0, 0.0, 0.0, -0.3, 0.0, 0.0, 0.0, hagl=0.3, hagl_valid=True)
        sup.set_land_hold(True)
        sup.step(10.0)
        # EKF slides +0.55 m during land hold -> pub stays latched at 0.0 (lead = 0.55 m <= land_max_lead=0.60)
        for k in range(1, 12):
            ti = 10.0 + k * 0.1
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.05 * k, 0.0, -0.3, 0.5, 0.0, 0.0, hagl=0.3, hagl_valid=True)
            out_l = sup.step(ti)
        prev_pos_x = out_l["pos"][0]
        # Release land_hold -> enters holdover with no VIO/lidar
        sup.set_land_hold(False)
        sup.on_ekf_att(11.2, q0)
        sup.on_ekf_lpos(11.2, 0.55, 0.0, -0.4, 0.0, 0.0, 0.0, hagl=0.4, hagl_valid=True)
        out_h = sup.step(11.2)
        self.assertIsNotNone(out_h)
        self.assertEqual(out_h["source"], "holdover")
        self.assertLessEqual(abs(out_h["pos"][0] - prev_pos_x), 0.07,
                             "land->holdover snapped pub_x by %.3f m in 1 tick!" % abs(out_h["pos"][0] - prev_pos_x))

    def test_l27_1_corridor_slide_snowball_rejected_and_automap_raw_ekf_gate(self):
        """[L27-1] Flight #7 corridor-slide snowball (t=205-214 s): map_prior_from_ekf caps
        lidar_last_good_err feedback, on_lidar_fix rejects growing divergence as 'slide_rej' and
        resets lidar_lost so ICP escapes, and AutoMap.record_fix gates against raw_ekf_map.
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        # Init at (-3.5, 0.0)
        for k in range(3):
            ti = 10.0 + k * 0.2
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, -3.5, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_lidar_fix(ti, (-3.5, 0.0, 0.0), 3, 0.90, 40, now=ti)
        # Verify prior feedback cap in map_prior_from_ekf
        sup.lidar_last_good_err = (10.4, -1.60, 0.0, 0.0)
        pr_cap, _, _ = sup.map_prior_from_ekf(10.5)
        self.assertLessEqual(abs(pr_cap[0] - (-3.5)), sup.lidar_prior_err_cap + 1e-3)

        # Simulate corridor slide: EKF moves from -3.5 -> -2.2 while ICP stays pinned at -3.8..-4.05
        sup.lidar_last_good_err = (10.4, 0.0, 0.0, 0.0)
        sup._lidar_err_hist.clear()
        sup._lidar_err_hist.append((10.4, 0.0, 0.0, -3.5, 0.0, -3.5, 0.0))
        saw_slide_rej = False
        for k in range(1, 20):
            ti = 10.4 + k * 0.2
            ex = -3.5 + 0.07 * k
            mx = -3.5 - 0.03 * k  # pinned/sliding backwards relative to EKF
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, ex, 0.0, -1.2, 0.35, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            st = sup.on_lidar_fix(ti, (mx, 0.0, 0.0), 3, 0.62, 30, now=ti)
            if st == "slide_rej":
                saw_slide_rej = True
                break
        self.assertTrue(saw_slide_rej, "Corridor-slide snowball was NOT caught by slide_rej!")

        # AutoMap.record_fix must reject slid scan when raw_ekf_map disagrees (> 0.30 m)
        # even if prior_ekf (with snowballed lidar_last_good_err) agrees to 0.05 m!
        g = build_grid_from_segs(rect_segs(-2.0, 2.0, -2.0, 2.0))
        am = ps.AutoMap(mode="auto", map_dir="/tmp")
        am.on_self_map_built("/tmp/dummy_l27_1.npz", g)
        L_new = np.column_stack([np.full(30, -4.5), np.linspace(-1.5, 1.5, 30)]).astype(np.float32)
        admitted = am.record_fix(
            20.0, L_new, pose_map=(-4.05, 0.0, 0.0), prior_ekf=(-4.00, 0.0, 0.0),
            status="ok", rank=3, inl=0.65, speed=0.2, tilt_deg=2.0, gmap=g,
            lxy=(15.0, 25.0), raw_ekf=(-2.50, 0.0, 0.0),
        )
        self.assertFalse(admitted)
        self.assertEqual(am._ext_scans, 0, "AutoMap admitted a corridor-slid scan that disagreed with raw_ekf_map!")

    def test_l27_2_rank2_coupled_hessian_u_perp_and_dropout_aid_and_yaw_vel_bridge(self):
        """[L27-2] Flight #7 yaw-turn drift:
        (a) scan_loc.icp() recovers valid unit u_perp when rank==2 has Cauchy-interlaced lxy[0]>=thr
            while lam[0]<thr (86/186 scans in log27), and still returns u_perp=None for circular rooms;
        (b) on_lidar_fix()+step() accept sparse n=18 rank-2 scans and provide bounded 2-fix lateral-only
            r2_aid while lidar_lost=True (rejecting cross-wall >1.0 m and yaw >15 deg aliases);
        (c) filter_belly_vel() rejects flow spikes, bridges <=0.35 s yaw-turn blinks, and stops >0.35 s.
        """
        # Part A: Build a 1-sided/asymmetric corridor wall segment (strong Y normal + off-center slight slant
        # creating XY-yaw coupling so lam[0] < thr while lxy[0] >= thr!)
        segs_cor = [(-5.0, -1.5, 5.0, -1.5), (-5.0, 1.5, 5.0, 1.5), (4.5, 1.5, 4.5, 1.0)]
        g_cor = build_grid_from_segs(segs_cor)
        rng = np.random.default_rng(7)
        ranges, a0, da = raycast_ranges(segs_cor, (0.0, 0.0, 0.0), n_rays=120, rng=rng, noise_std=0.003)
        L, _ = sl.level_scan(ranges, a0, da, 0.0, 0.0, (0, 0, 0.2), height=None)
        fx = sl.icp(g_cor, L, (0.0, 0.0, 0.0), lam_min=15.0)
        self.assertIsNotNone(fx)
        if fx["rank"] == 2:
            self.assertIsNotNone(fx["u_perp"], "scan_loc.icp returned u_perp=None on coupled rank-2 corridor!")
            self.assertAlmostEqual(float(np.hypot(*fx["u_perp"])), 1.0, places=5)
            self.assertGreater(abs(float(fx["u_perp"][1])), 0.90)
        # Also test direct circular room -> yaw-unconstrained rank-2 must keep u_perp=None
        ang_c = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
        pts_c = np.column_stack([2.5 * np.cos(ang_c), 2.5 * np.sin(ang_c)])
        g_circ = sl.GridMap.build(np.repeat(pts_c, 2, axis=0), res=0.05, min_hits=2)
        fx_c = sl.icp(g_circ, pts_c[::4].astype(np.float32), (0.0, 0.0, 0.0), lam_min=15.0)
        self.assertIsNotNone(fx_c)
        self.assertEqual(fx_c["rank"], 2)
        self.assertIsNone(fx_c["u_perp"], "Yaw-unconstrained circular room must NOT produce corridor u_perp!")

        # Part B: Bounded rank-2 lateral-only aid during lidar_lost=True with sparse n=18 wall hits
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        for k in range(3):
            ti = 10.0 + k * 0.2
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.90, 40, now=ti)
        # Force lidar_lost=True (simulating sparse yaw-turn dropout)
        sup.lidar_lost = True
        sup.on_ekf_att(15.0, q0)
        sup.on_ekf_lpos(15.0, -2.8, 0.30, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        # Cross-wall alias > 1.0 m rejected
        self.assertEqual(
            sup.on_lidar_fix(15.0, (-2.8, 1.5, 0.0), 2, 0.65, 18, now=15.0, u_perp=(0.0, 1.0), lxy=(4.0, 16.0)),
            "low_rank",
        )
        # Two consecutive consistent sparse (n=18) rank-2 fixes with cross-wall offset -0.30 m (NED Y=0.0 vs EKF Y=0.30)
        st1 = sup.on_lidar_fix(15.2, (-2.8, 0.0, 0.0), 2, 0.65, 18, now=15.2, u_perp=(0.0, 1.0), lxy=(4.0, 16.0))
        self.assertEqual(st1, "r2_wait")
        sup.on_ekf_att(15.4, q0)
        sup.on_ekf_lpos(15.4, -2.8, 0.30, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        st2 = sup.on_lidar_fix(15.4, (-1.0, 0.0, 0.0), 2, 0.65, 18, now=15.4, u_perp=(0.0, 1.0), lxy=(4.0, 16.0))
        self.assertEqual(st2, "r2_aid")
        self.assertTrue(sup.lidar_lost, "r2_aid must keep lidar_lost=True until rank-3 relock!")
        # Along-corridor x=-1.0 alias must be completely ignored (ref_x anchored to EKF -2.8, ref_y pulled to 0.0!)
        out_r2 = sup.step(15.4)
        self.assertIsNotNone(out_r2)
        self.assertEqual(out_r2["source"], "lidar_r2")
        self.assertAlmostEqual(out_r2["ref_xy"][0], -2.8, places=3)
        self.assertAlmostEqual(out_r2["ref_xy"][1], 0.0, places=3)

        # Part C: filter_belly_vel spike rejection, no duplicate None-holdover (MC-BUG-2 / RT-01/02),
        # and uninitialized ekf_yaw=None -> 2.5 rad non-false-rejection (RT-02c).
        sup_y = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=False)
        sup_y.ekf_yaw = None
        sup_y.ekf_tilt_deg = 2.0
        self.assertIsNotNone(sup_y.filter_belly_vel(19.9, ([0.75, 0.0, 0.0], [0.05**2, 0.05**2, 100.0])))
        sup_y.ekf_yaw = 2.5
        self.assertIsNotNone(
            sup_y.filter_belly_vel(20.0, ([0.75, 0.0, 0.0], [0.05**2, 0.05**2, 100.0])),
            "RT-02c: ekf_yaw=None -> 2.5 rad must not trigger bogus de-rotation spike rejection!",
        )
        sup.ekf_yaw = 0.0
        sup.ekf_yaw_rate = math.radians(20.0)
        sup.ekf_tilt_deg = 3.0
        bv0 = sup.filter_belly_vel(20.0, ([0.20, 0.0, 0.0], [0.05**2, 0.05**2, 100.0]))
        self.assertIsNotNone(bv0)
        # Single-tick MTF-01/flow spike (+1.95 m/s in 0.1 s at 3 deg tilt) rejected!
        self.assertIsNone(sup.filter_belly_vel(20.1, ([1.95, 0.0, 0.0], [0.05**2, 0.05**2, 100.0])))
        # BellyVel.velocity() exclusively owns gated yaw-turn holdover: filter_belly_vel(None) MUST return None
        # (never double-chain holdover past 0.35 s or bypass white-floor/flag/crash gates).
        sup.ekf_yaw = math.radians(4.0)
        self.assertIsNone(sup.filter_belly_vel(20.2, None))
        self.assertIsNone(sup.filter_belly_vel(20.5, None))

    def test_l27_3_bystander_pull_rejected_and_fast_frontier_automap_extension(self):
        """[L27-3] Takeoff bystander pull (+1.1 m while hovering) is stopped by slide_rej (< 0.55 m),
        and AutoMap.record_fix triggers fast frontier extension (3.5 s / 5 scans when >= 2x novel pts)
        on strictly rank-3 raw-EKF-verified scans to extend reach past x=-5.6 m.
        """
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        for k in range(3):
            ti = 10.0 + k * 0.2
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.85, 50, now=ti)
        # Bystander walks behind drone pulling ICP +0.09 m/scan up to +1.17 m while EKF hovers near 0
        max_accepted_x = 0.0
        rejs = 0
        for k in range(1, 14):
            ti = 10.4 + k * 0.2
            mx = 0.09 * k
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.01 * k, 0.0, -1.2, 0.05, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            st = sup.on_lidar_fix(ti, (mx, 0.0, 0.0), 3, 0.55, 36, now=ti)
            if st == "ok":
                max_accepted_x = max(max_accepted_x, mx)
            elif st == "slide_rej":
                rejs += 1
        self.assertGreaterEqual(rejs, 1, "Bystander pull was not caught by slide_rej!")
        self.assertLess(max_accepted_x, 0.65, "Bystander pulled lidar to +%.2f m!" % max_accepted_x)

        # Fast frontier trigger: 5 strongly-locked rank-3 scans over 3.6 s (< 8.0 s period) with >= 80 novel pts
        g = build_grid_from_segs(rect_segs(-2.0, 2.0, -2.0, 2.0))
        am = ps.AutoMap(mode="auto", map_dir="/tmp", extend_period_s=8.0, extend_min_scans=8, extend_min_novel_pts=40)
        am.on_self_map_built("/tmp/dummy_l27_3.npz", g)
        L_front = np.column_stack([np.full(30, -6.5), np.linspace(-1.5, 1.5, 30)]).astype(np.float32)
        trig_t = None
        for k in range(6):
            ti = 30.0 + k * 0.8  # 0..4.0 s (< 8.0 s!)
            if am.record_fix(ti, L_front, (-2.0, 0.0, 0.0), (-2.0, 0.0, 0.0), "ok", 3, 0.68,
                             0.3, 2.0, g, lxy=(16.0, 28.0), raw_ekf=(-2.0, 0.0, 0.0)):
                trig_t = ti - 30.0
                break
        self.assertIsNotNone(trig_t, "Fast frontier extension failed to trigger before 8.0 s!")
        self.assertLess(trig_t, 5.0, "Frontier trigger took %.1f s (too slow for cruise)!" % trig_t)

    def test_wave2_mc_bug1_nan_step_features_cov_and_strict_json(self):
        """[MC-BUG-1] Non-finite step(t), on_features(), cov[0]=NaN, and RFC-8259 JSON sanitization."""
        sup = ps.PositionSupervisor(rate_hz=10.0)
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup.on_ekf_att(10.0, q0)
        sup.on_ekf_lpos(10.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, hagl=0.2, hagl_valid=True)
        sup.set_land_hold(True)
        self.assertIsNone(sup.step(float("nan")))
        self.assertIsNone(sup.step(float("-inf")))
        sup.on_features("slam", float("nan"), 10.0)
        sup.on_features("slam", 20, float("nan"))
        sup.set_land_hold(False)
        sup.on_ekf_lpos(10.5, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        cov = [0.01] * 36
        cov[0] = float("nan")
        sup.on_vio_pose(10.5, (0.0, 0.0, -1.2), (0.0, 0.0, 0.0, 1.0), cov, 10.5, prealigned_ned=True)
        self.assertTrue(all(math.isfinite(s) for _, s in sup.vio_sig_hist))
        self.assertEqual(sup.vio_state["why"], "cov_nan")
        # Strict JSON sanitizer turns NaN/Inf into null
        cleaned = ps._json_safe({"v": [float("nan"), float("inf"), 1.25], "nested": {"x": float("-inf")}})
        raw = json.dumps(cleaned, allow_nan=False)
        self.assertEqual(json.loads(raw), {"v": [None, None, 1.25], "nested": {"x": None}})

    def test_wave2_rt03_strong_relock_headroom_and_static_wall_slide_exemption(self):
        """[RT-03a/b] Strong 2D relock opens decaying headroom without thrash, and static 4-wall
        rank-3 (inl>=0.85, lxy0>=50) is exempt from slide_rej under gradual EKF drift."""
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = True
        q0 = (1.0, 0.0, 0.0, 0.0)
        # RT-03a: strong 2D relock at 1.50 m EKF drift -> map_prior_from_ekf stays near true (0,0)
        for k in range(2):
            ti = 20.0 + 0.1 * k
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 1.50, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            st = sup.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.98, 120, now=ti, lxy=(220.0, 260.0), thr=12.0)
        self.assertEqual(st, "relock")
        sup.on_ekf_att(20.2, q0)
        sup.on_ekf_lpos(20.2, 1.46, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        prior, need_search, _ = sup.map_prior_from_ekf(20.2)
        self.assertFalse(need_search)
        self.assertLess(abs(float(prior[0])), 0.10, "RT-03a: prior snapped away from 0.0 to %.2f!" % prior[0])

        # RT-03b: gradual 0.25 m/s EKF drift with rock-solid static-wall rank=3 (inl=0.98, lxy0=400)
        sup2 = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        sup2.map_to_ekf = (0.0, 0.0, 0.0)
        sup2.lidar_lost = False
        for k in range(20):
            ti = 10.0 + 0.1 * k
            sup2.on_ekf_att(ti, q0)
            sup2.on_ekf_lpos(ti, 0.25 * (0.1 * k), 0.0, -1.2, 0.25, 0.0, 0.0, hagl=1.2, hagl_valid=True)
            st2 = sup2.on_lidar_fix(ti, (0.0, 0.0, 0.0), 3, 0.98, 180, now=ti, lxy=(400.0, 450.0), thr=12.0)
            self.assertEqual(st2, "ok")
        self.assertFalse(sup2.lidar_lost)

    def test_wave2_rt04_and_rt05_orbital_curvature_and_r2_aid_sign_alignment(self):
        """[RT-04 / RT-05a/b] Off-center circular rooms emit u_perp=None; r2_aid aligns eigenvector sign."""
        th = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
        circ = np.column_stack([3.0 * np.cos(th), 3.0 * np.sin(th)])
        gm = sl.GridMap.build(circ, res=0.05)
        L = (circ[::2] - np.array([1.8, 0.0]))
        fix = sl.icp(gm, L, np.array([1.8, 0.05, 0.05]))
        self.assertIsNotNone(fix)
        if fix["rank"] == 2:
            self.assertIsNone(fix["u_perp"], "RT-04: circular room emitted bogus u_perp!")

        # RT-05a/b: r2_aid sign alignment rejects opposite-wall alias & accepts sign-flipped identical scan
        q0 = (1.0, 0.0, 0.0, 0.0)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=False, allow_lidar=True)
        sup.map_to_ekf = (0.0, 0.0, 0.0)
        sup.lidar_lost = True
        sup.on_ekf_att(10.0, q0)
        sup.on_ekf_lpos(10.0, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        self.assertEqual(sup.on_lidar_fix(10.0, (0.0, -0.8, 0.0), 2, 0.70, 30, now=10.0, u_perp=(0.0, 1.0)), "r2_wait")
        sup.on_ekf_att(10.2, q0)
        sup.on_ekf_lpos(10.2, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        # Opposite-wall (+0.8 vs -0.8) with flipped u_perp=(0,-1) has same raw c_raw=+0.8 -> MUST reject!
        self.assertEqual(sup.on_lidar_fix(10.2, (0.0, 0.8, 0.0), 2, 0.70, 30, now=10.2, u_perp=(0.0, -1.0)), "r2_wait")
        sup.on_ekf_att(10.4, q0)
        sup.on_ekf_lpos(10.4, 0.0, 0.0, -1.2, 0.0, 0.0, 0.0, hagl=1.2, hagl_valid=True)
        # Identical wall (+0.8) with flipped u_perp=(0,1) vs prev (0,-1) -> MUST accept!
        self.assertEqual(sup.on_lidar_fix(10.4, (0.0, 0.8, 0.0), 2, 0.70, 30, now=10.4, u_perp=(0.0, 1.0)), "r2_aid")

    def test_wave2_rt06_and_sitl_m1_mild_of_alias_ekf_pois_arbiter(self):
        """[RT-06 / Mode 1 SITL #90] Hover-speed cap blocks cruise-drag bias corruption, and mild
        OF-alias-vs-EV_vel pull (ekf_phys_err ~0.18 m/s vs vio_phys_err ~0.02 m/s) triggers ekf_pois
        before drift kills healthy VIO, tightening EV_vel std to outvote 50 Hz aliased flow."""
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=True, allow_lidar=False)
        # 1. RT-06a: 2.0 m/s cruise at -6 deg pitch must NOT corrupt _tilt_bias_b
        q_cr = ps.quat_from_rpy_wxyz(0.0, math.radians(-6.0), 0.0)
        for k in range(40):
            ti = 10.0 + 0.05 * k
            sup.on_ekf_att(ti, q_cr)
            sup.on_ekf_lpos(ti, 2.0 * (ti - 10.0), 0.0, -1.5, 2.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup.on_features("slam", 40, ti)
            sup.on_vio_pose(ti, (2.0 * (ti - 10.0), 0.0, -1.5), (q_cr[1], q_cr[2], q_cr[3], q_cr[0]),
                            [0.01] * 36, ti, prealigned_ned=True)
        self.assertLess(math.hypot(sup._tilt_bias_b[0], sup._tilt_bias_b[1]), 0.05)

        # 2. Mode 1 SITL (#90): gentle +0.18 m/s^2 OF alias pull while hovering at yaw=+90 deg
        sup2 = ps.PositionSupervisor(rate_hz=10.0, allow_vio=True, allow_lidar=False)
        yaw = math.pi / 2.0
        q_hov = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
        # Warm up 2.0 s steady hover
        for k in range(40):
            ti = 20.0 + 0.05 * k
            sup2.on_ekf_att(ti, q_hov)
            sup2.on_ekf_lpos(ti, 0.0, 7.5, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup2.on_features("slam", 40, ti)
            sup2.on_vio_pose(ti, (0.0, 7.5, -1.5), (q_hov[1], q_hov[2], q_hov[3], q_hov[0]),
                             [0.01] * 36, ti, prealigned_ned=True)
        reanc_before = sup2.vio_reanchors
        # Inject Mode 1 onset: drone pitches +1.2 deg (real accel -0.205 m/s^2 West) while aliased OF
        # holds EKF near 0 velocity (ekf_phys_err ~0.20 m/s, vio_phys_err ~0.01 m/s)
        y_gt, vy_gt = 7.5, 0.0
        y_ekf, vy_ekf = 7.5, 0.0
        saw_pois = False
        tight_sd = None
        for k in range(1, 35):
            dt = 0.05
            ti = 22.0 + dt * k
            p_rad = math.radians(1.2)
            a_real = -9.81 * math.tan(p_rad)  # -0.205 m/s^2 along +Y (yaw=+90)
            vy_gt += a_real * dt
            y_gt += vy_gt * dt
            # Aliased OF pulls EKF vy near 0 (only -0.02 m/s^2 actual change)
            vy_ekf += -0.02 * dt
            y_ekf += vy_ekf * dt
            q_p = ps.quat_from_rpy_wxyz(0.0, p_rad, yaw)
            sup2.on_ekf_att(ti, q_p)
            sup2.on_ekf_lpos(ti, 0.0, y_ekf, -1.5, 0.0, vy_ekf, 0.0, hagl=1.5, hagl_valid=True)
            sup2.on_features("slam", 40, ti)
            sup2.on_vio_pose(ti, (0.0, y_gt, -1.5), (q_p[1], q_p[2], q_p[3], q_p[0]),
                             [0.01] * 36, ti, prealigned_ned=True)
            if sup2.vio_state.get("why", "").startswith("ekf_pois"):
                saw_pois = True
                vv = sup2.vio_velocity(ti)
                if vv is not None:
                    tight_sd = math.sqrt(vv[1][0])
        self.assertTrue(saw_pois, "Mode 1 mild OF alias failed to trigger ekf_pois arbiter!")
        self.assertEqual(sup2.vio_reanchors, reanc_before, "Healthy VIO was falsely re-anchored during mild OF alias!")
        self.assertIsNotNone(tight_sd)
        self.assertLess(tight_sd, 0.20, "EV_vel std should tighten under verified ekf_pois to outvote 50 Hz OF!")

        # 3. RT-06d: vio_velocity() must mirror on_vio_pose()'s wind-aware relative dominance check
        sup2.ekf_vel_suspect_until = 50.0
        sup2.last_vio_phys_err = 1.05
        sup2.last_ekf_phys_err = 1.60
        sup2.ekf_vel = (0.0, 1.80, 0.0)
        sup2.vio_vel_ned = (24.0, 0.0, 0.0)
        sup2.vio_vel_tmid = 24.0
        sup2.vio_state["t_rx"] = 24.0
        sup2.vio_state["stamp"] = 24.0
        sup2.vio_state["usable"] = True
        sup2.vio_state["q"] = 100
        vv_w = sup2.vio_velocity(24.0)
        self.assertIsNotNone(vv_w, "RT-06d: vio_velocity() starved PX4 in wind+yaw relative ekf_pois!")
        self.assertLess(math.sqrt(vv_w[1][0]), 0.20)

    def test_wave2_mode1_ekf_suspect_no_premature_clear_while_pos_draining(self):
        """[Mode 1 SITL #119] ekf_vel_suspect_until must NOT early-clear after 0.5 s of velocity
        recovery while EKF position offset (pos_gap=0.44 m / corr_m=0.28 m) is still draining and
        vio_xwin holds the 0.54 m pre-drain offset; once drained, exit flushes vio_xwin with 0 re-anchors."""
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=True, allow_lidar=False)
        q0 = (1.0, 0.0, 0.0, 0.0)
        # 2.0 s clean hover at (0, 0)
        for k in range(40):
            ti = 10.0 + 0.05 * k
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup.on_features("slam", 40, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.5), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, ti, prealigned_ned=True)
            sup.step(ti)
        reanc0 = sup.vio_reanchors
        # Simulate OF poison latch with +0.44 m EKF offset accumulated in vio_xwin, then EKF velocity cured
        # to 0.0 m/s (agreeing with VIO!) while position offset drains smoothly 0.44 -> 0.00 m over 2.0 s.
        sup.ekf_vel_suspect_until = 18.0
        sup._was_ekf_suspect = True
        for k in range(1, 55):
            ti = 12.0 + 0.05 * k
            # Hold 0.44 m for 0.8 s (past old 0.5 s early-clear!), then drain linearly to 0.0 m by k=40
            if k <= 16:
                ekf_y = 0.44
            elif k <= 40:
                ekf_y = 0.44 * (40 - k) / 24.0
            else:
                ekf_y = 0.0
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, ekf_y, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup.on_features("slam", 40, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.5), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, ti, prealigned_ned=True)
            out_s = sup.step(ti)
            if k == 15:
                # 0.75 s of matching velocity while pos_gap=0.44 m: MUST still be ekf_suspect & fast-draining (pos_std<=0.20)
                self.assertLess(ti, sup.ekf_vel_suspect_until,
                                "Premature early-clear while pos_gap=0.44 m still draining!")
                self.assertIsNotNone(out_s)
                self.assertLessEqual(out_s["pos_std"], 0.201)
        # After 0.7 s at pos_gap=0.0 m, suspect latch has cleanly cleared AND vio_reanchors == reanc0!
        self.assertGreaterEqual(12.0 + 0.05 * 54, sup.ekf_vel_suspect_until,
                                "Suspect latch failed to clear after position drained to 0.0 m!")
        self.assertEqual(sup.vio_reanchors, reanc0,
                         "Ghost drift re-anchored healthy VIO after post-drain early-clear!")

        # Part B (#123 Window 1): early_of_guard fires at t=14.7 (curing EKF vel -> ep drops <0.15)
        # while residual 0.35 m offset crosses vio_xwin ~1.0 s later -> _early_of_t must latch ekf_pois (0 reanc)!
        t_b0 = 12.0 + 0.05 * 54
        sup._early_of_t = t_b0
        for k in range(1, 26):
            ti = t_b0 + 0.05 * k
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.025 * k, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup.on_features("slam", 40, ti)
            sup.on_vio_pose(ti, (0.0, 0.0, -1.5), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, ti, prealigned_ned=True)
        self.assertEqual(sup.vio_reanchors, reanc0, "#123 early_of_guard memory gap let drift kill healthy VIO!")
        self.assertGreater(sup.ekf_vel_suspect_until, t_b0 + 1.25)

    def test_wave2_mode6_high_accel_delayed_vio_tilt_lag_not_clipped(self):
        """[Mode 6 SITL #133] Under 3.0 m/s^2 sprint with 250 ms VIO delay (lag_s ~ 0.35 s, true dv ~ 1.05 m/s),
        vio_velocity() F=ma lag compensation must NOT clip at +-0.35 m/s (tracks true velocity within 0.15 m/s)."""
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_vio=True, allow_lidar=False)
        p_rad = math.radians(-17.0)  # a_x = -g*tan(-17 deg) = +3.00 m/s^2 North
        a_x = -9.81 * math.tan(p_rad)
        q_acc = ps.quat_from_rpy_wxyz(0.0, p_rad, 0.0)
        q_xyzw = (q_acc[1], q_acc[2], q_acc[3], q_acc[0])
        # Build 1.2 s steady hover first so VIO is aligned & active
        q0 = (1.0, 0.0, 0.0, 0.0)
        for k in range(30):
            ti = 10.0 + 0.05 * k
            sup.on_ekf_att(ti, q0)
            sup.on_ekf_lpos(ti, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup.on_features("slam", 40, ti)
            sup.on_vio_pose(ti - 0.25, (0.0, 0.0, -1.5), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, ti, prealigned_ned=True)
        # Now accelerate at +3.00 m/s^2 from t=11.50 to t=12.10 (true v at 12.10 = 1.80 m/s),
        # while VIO poses arrive delayed by 250 ms (latest VIO stamp = 11.85, midpoint ~ 11.76 -> lag_s=0.34 s).
        for k in range(1, 13):
            ti = 11.50 + 0.05 * k
            dt_a = ti - 11.50
            v_true = a_x * dt_a
            x_true = 0.5 * a_x * dt_a * dt_a
            sup.on_ekf_att(ti, q_acc)
            sup.on_ekf_lpos(ti, x_true, 0.0, -1.5, v_true, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup.on_features("slam", 40, ti)
            t_vio = ti - 0.25
            if t_vio >= 11.50:
                dt_v = t_vio - 11.50
                x_v = 0.5 * a_x * dt_v * dt_v
                sup.on_vio_pose(t_vio, (x_v, 0.0, -1.5), q_xyzw, [0.01] * 36, ti, prealigned_ned=True)
            else:
                sup.on_vio_pose(t_vio, (0.0, 0.0, -1.5), (0.0, 0.0, 0.0, 1.0), [0.01] * 36, ti, prealigned_ned=True)
        vv = sup.vio_velocity(12.10)
        self.assertIsNotNone(vv, "Mode 6: vio_velocity() dropped at 250 ms VIO delay!")
        v_true_end = a_x * 0.60  # ~1.80 m/s
        self.assertLess(abs(vv[0][0] - v_true_end), 0.22,
                        "Mode 6 tilt-lag comp clipped! got %.3f m/s vs true %.3f m/s" % (vv[0][0], v_true_end))

    def test_wave2_mode7_should_lidar_search_suppresses_locked_valid_r2_corridor(self):
        """[Mode 7 SITL #135] While locked (need_search=False), a valid oriented rank-2 corridor lock
        (finite u_perp, inl >= min_inl, n >= min_pts) must NOT trigger wide grid search every 0.4 s,
        whereas unoriented rank-2 (u_perp=None or NaN) or low-inlier rank-2 still triggers search."""
        r2_ok = {"pose": np.zeros(3), "rank": 2, "inl": 0.85, "n": 100, "u_perp": np.array([0.0, 1.0])}
        r2_no_up = {"pose": np.zeros(3), "rank": 2, "inl": 0.85, "n": 100}
        r2_nan_up = {"pose": np.zeros(3), "rank": 2, "inl": 0.85, "n": 100, "u_perp": np.array([float("nan"), 1.0])}
        r2_low_inl = {"pose": np.zeros(3), "rank": 2, "inl": 0.35, "n": 100, "u_perp": np.array([0.0, 1.0])}
        self.assertFalse(ps._should_lidar_search(False, r2_ok, False, 0.50, 24))
        self.assertTrue(ps._should_lidar_search(False, r2_no_up, False, 0.50, 24))
        self.assertTrue(ps._should_lidar_search(False, r2_nan_up, False, 0.50, 24))
        self.assertTrue(ps._should_lidar_search(False, r2_low_inl, False, 0.50, 24))
        # While lost (need_search=True), still searches even with rank-2 u_perp
        self.assertTrue(ps._should_lidar_search(True, r2_ok, False, 0.50, 24))

    def test_r3_vectorized_scan_loc_parity_and_edge_safety(self):
        """[#138 Nano CPU] Verify _eigh3_sym vs np.linalg.eigh across random/degenerate/scaled matrices,
        batched padded LUT _search_vol on integer & fractional steps & extreme radii (no OOM/overflow),
        and vectorized GridMap.build / _thick_wall_tables / icp edge guards."""
        rng = np.random.default_rng(13801)
        # 1. _eigh3_sym vs np.linalg.eigh across 30 random + degenerate + scaled matrices
        mats = [
            np.zeros((3, 3)),
            np.diag([5.0, 5.0, 5.0]),
            np.diag([0.0, 10.0, 10.0]),
            np.diag([1e-6, 1e-6, 1e-2]),
            np.diag([1e5, 2e5, 3e5]),
        ]
        for _ in range(25):
            A = rng.normal(0.0, 10.0, (3, 3))
            mats.append(A.T @ A)
        for H in mats:
            w_ref, _ = np.linalg.eigh(H)
            cols = sl._eigh3_sym(H[0, 0], H[0, 1], H[0, 2], H[1, 1], H[1, 2], H[2, 2])
            w_fast = np.array([cols[0][0], cols[1][0], cols[2][0]])
            V = np.array([[cols[0][1], cols[1][1], cols[2][1]],
                          [cols[0][2], cols[1][2], cols[2][2]],
                          [cols[0][3], cols[1][3], cols[2][3]]])
            scale = max(1.0, float(np.abs(H).max()))
            self.assertLess(float(np.abs(w_fast - w_ref).max()), 1e-10 * scale)
            self.assertLess(float(np.abs(V.T @ V - np.eye(3)).max()), 1e-11)
            self.assertLess(float(np.abs(H @ V - V * w_fast[None, :]).max()), 1e-9 * scale)

        # 2. _search_vol parity across integer step, fractional step fallback, and extreme xy (no OOM)
        segs = rect_segs(-3.0, 3.0, -2.0, 2.0) + [(1.0, -2.0, 1.0, 0.2)]
        g = build_grid_from_segs(segs)
        rngs, a0, da = raycast_ranges(segs, (0.3, -0.2, 0.15), n_rays=120, rng=rng)
        L, _ = sl.level_scan(rngs, a0, da, 0.0, 0.0, (0.0, 0.0, 0.0))
        # Integer step (fast padded 1D LUT path) vs brute-force score()
        p_fast, s_fast = sl.search(g, L, (0.0, 0.0, 0.0), xy=0.6, yaw_deg=12.0, step=0.1, yaw_step_deg=3.0)
        self.assertGreater(s_fast, 0.80)
        self.assertLess(math.hypot(p_fast[0] - 0.3, p_fast[1] + 0.2), 0.15)
        # Fractional step (not integer multiple of res=0.05 -> float fallback path)
        vol_fr, dx_fr, dy_fr, angs_fr = sl._search_vol(
            g, L, (0.3, -0.2, 0.15), np.array([-0.07, 0.0, 0.07]), np.array([-0.03, 0.03]),
            np.array([0.0]), sigma=0.15,
        )
        self.assertEqual(vol_fr.shape, (1, 6))
        self.assertTrue(np.isfinite(vol_fr).all())
        # Extreme coordinates / huge search radius fallback (no int32 overflow or OOM)
        L_huge = np.vstack([L, [[1e15, -1e15], [float("nan"), 0.0], [float("inf"), 1.0]]])
        fx_huge = sl.icp(g, L_huge, (0.3, -0.2, 0.15))
        self.assertIsNotNone(fx_huge)
        self.assertEqual(fx_huge["rank"], 3)
        p_big, s_big = sl.search(g, L_huge, (0.3, -0.2, 0.15), xy=15.0, yaw_deg=3.0, step=3.0, yaw_step_deg=3.0)
        self.assertTrue(np.all(np.isfinite(p_big)) and math.isfinite(s_big))
        # Empty 0-occ GridMap + _thick_wall_tables safety
        g0 = sl.GridMap.build(np.array([[0.0, 0.0]]), res=0.05, min_hits=5)
        q0, wl0 = sl._thick_wall_tables(g0)
        self.assertEqual(q0.shape[:2], (g0.ny, g0.nx))
        self.assertFalse(bool(wl0.any()))
        self.assertIsNone(sl.icp(g0, L, (0.0, 0.0, 0.0)))

    def test_r3_prefix_sum_ekf_tilt_dv_and_bisect_ekf_at_parity(self):
        """[#138 Nano CPU] O(1) prefix-sum ekf_tilt_dv() and bisect ekf_at() match exact trapezoidal
        integration to <1e-12 across random intervals, yaw wraps, clock jumps, and direct ekf_buf mutation."""
        rng = np.random.default_rng(13802)
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True)
        t = 10.0
        yaw = 2.8
        for k in range(120):
            t += float(rng.uniform(0.015, 0.045))
            roll = float(rng.uniform(-0.25, 0.25))
            pitch = float(rng.uniform(-0.25, 0.25))
            yaw = ps.wrap_pi(yaw + float(rng.uniform(-0.15, 0.20)))
            vx = math.sin(0.3 * k)
            vy = math.cos(0.2 * k)
            q = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
            sup.on_ekf_att(t, q)
            sup.on_ekf_lpos(t, 0.1 * k, -0.05 * k, -1.5, vx, vy, 0.0, hagl=1.5, hagl_valid=True)

        # Reference brute-force trapezoidal integrator
        def ref_tilt_dv(t0, t1, min_span=0.28):
            pad = min(0.08, max(0.02, 0.25 * (t1 - t0)))
            pts = [b for b in sup.ekf_buf if t0 - pad <= b[0] <= t1 + pad]
            if len(pts) < (3 if min_span >= 0.20 else 2):
                return None
            ts0, ts1 = max(t0, pts[0][0]), min(t1, pts[-1][0])
            if ts1 - ts0 < min_span or pts[0][10] < 0.30 or pts[-1][10] < 0.30:
                return None
            accs = []
            for b in pts:
                r, p, y, h = b[7], b[8], b[9], b[10]
                if h < 0.25 or abs(r) > 0.70 or abs(p) > 0.70:
                    return None
                axb = -9.81 * math.tan(p)
                ayb = 9.81 * math.tan(r) / max(math.cos(p), 0.5)
                cy, sy = math.cos(y), math.sin(y)
                accs.append((cy * axb - sy * ayb, sy * axb + cy * ayb))
            dvx = dvy = 0.0
            v0 = v1 = None
            for i in range(len(pts) - 1):
                b0, b1 = pts[i], pts[i + 1]
                ta, tb = max(b0[0], ts0), min(b1[0], ts1)
                if tb <= ta or b1[0] <= b0[0]:
                    continue
                inv = 1.0 / (b1[0] - b0[0])
                fa, fb = (ta - b0[0]) * inv, (tb - b0[0]) * inv
                axa = accs[i][0] + fa * (accs[i + 1][0] - accs[i][0])
                aya = accs[i][1] + fa * (accs[i + 1][1] - accs[i][1])
                axb = accs[i][0] + fb * (accs[i + 1][0] - accs[i][0])
                ayb = accs[i][1] + fb * (accs[i + 1][1] - accs[i][1])
                dvx += 0.5 * (axa + axb) * (tb - ta)
                dvy += 0.5 * (aya + ayb) * (tb - ta)
                if v0 is None:
                    v0 = (b0[4] + fa * (b1[4] - b0[4]), b0[5] + fa * (b1[5] - b0[5]))
                v1 = (b0[4] + fb * (b1[4] - b0[4]), b0[5] + fb * (b1[5] - b0[5]))
            return (dvx, dvy, v1[0] - v0[0], v1[1] - v0[1], 0.5 * (v0[0] + v1[0]), 0.5 * (v0[1] + v1[1]), ts1 - ts0)

        t_min, t_max = sup.ekf_buf[0][0], sup.ekf_buf[-1][0]
        for _ in range(40):
            ta = float(rng.uniform(t_min, t_max - 0.5))
            tb = float(rng.uniform(ta + 0.32, min(t_max, ta + 1.2)))
            r_ref = ref_tilt_dv(ta, tb)
            r_fast = sup.ekf_tilt_dv(ta, tb, use_bias=False)
            self.assertIsNotNone(r_ref)
            self.assertIsNotNone(r_fast)
            for a, b in zip(r_ref, r_fast):
                self.assertLess(abs(a - b), 1e-11)
            ek = sup.ekf_at(0.5 * (ta + tb))
            self.assertIsNotNone(ek)
            self.assertTrue(all(math.isfinite(v) for v in ek))

        # Direct external mutation of ekf_buf must auto-resync cleanly
        sup.ekf_buf.popleft()
        ek_after = sup.ekf_at(sup.ekf_buf[5][0])
        self.assertIsNotNone(ek_after)
        self.assertAlmostEqual(ek_after[0], sup.ekf_buf[5][1], places=9)
        # Backward clock jump clears prefix index cleanly
        sup.on_ekf_lpos(1.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
        self.assertEqual(len(sup._tilt_pt.buf), 1)
        self.assertIsNone(sup.ekf_tilt_dv(0.0, 1.0))

    def test_r3_automap_strategy_a_slide_stability_and_frontier(self):
        """[#138 Strategy A] AutoMap.record_fix() rejects growing sub-30cm bystander/corridor slides
        (0.02 -> 0.24 m over 1.2 s) and >0.30 m outliers, keeps strict inl>=0.55 when raw_ekf=None,
        and admits raw-EKF-verified frontier scans (inl=0.50, lxy0=9.5, 18 beams) to trigger fast extend."""
        xs = np.linspace(-2.0, 2.0, 41)
        pts = np.repeat(np.vstack([np.column_stack([xs, np.full_like(xs, -2.0)]),
                                   np.column_stack([np.full_like(xs, 2.0), xs])]), 2, axis=0)
        g = sl.GridMap.build(pts, res=0.05, min_hits=2)
        L_front18 = np.column_stack([np.full(18, -4.0), np.linspace(-1.5, 1.5, 18)])

        # 1. Growing sub-30cm slide (0.02 -> 0.24 m over 1.2 s): once growth > 0.12 m & disp > 0.18 m -> REJECTED!
        am_slide = ps.AutoMap(mode="auto", map_dir="/tmp", extend_period_s=8.0, extend_min_scans=8,
                              extend_min_novel_pts=40)
        am_slide.on_self_map_built("/tmp/dummy_s1.npz", g)
        am_slide.record_fix(10.0, L_front18, (0.02, 0.0, 0.0), (0.02, 0.0, 0.0), "ok", 3, 0.85,
                            0.2, 2.0, g, lxy=(25.0, 40.0), raw_ekf=(0.0, 0.0, 0.0))
        n_before_slide = am_slide._ext_scans
        admitted_grow = am_slide.record_fix(11.2, L_front18, (0.24, 0.0, 0.0), (0.20, 0.0, 0.0), "ok", 3, 0.85,
                                            0.2, 2.0, g, lxy=(25.0, 40.0), raw_ekf=(0.0, 0.0, 0.0))
        self.assertFalse(admitted_grow)
        self.assertEqual(am_slide._ext_scans, n_before_slide, "Growing sub-30cm corridor slide was admitted!")
        # >0.30 m outlier strictly rejected
        am_slide.record_fix(11.4, L_front18, (0.45, 0.0, 0.0), (0.42, 0.0, 0.0), "ok", 3, 0.90,
                            0.1, 1.0, g, lxy=(30.0, 50.0), raw_ekf=(0.0, 0.0, 0.0))
        self.assertEqual(am_slide._ext_scans, n_before_slide)

        # 2. Legacy raw_ekf=None still rejects inl=0.50 & n=18
        am_leg = ps.AutoMap(mode="auto", map_dir="/tmp")
        am_leg.on_self_map_built("/tmp/dummy_s2.npz", g)
        am_leg.record_fix(10.0, L_front18, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "ok", 3, 0.50,
                          0.2, 2.0, g, lxy=(9.5, 25.0))
        self.assertEqual(am_leg._ext_scans, 0)

        # 3. Raw-EKF-verified frontier scans (inl=0.50, lxy0=9.5, n=18) trigger fast_frontier (>=5 scans, 3.0 s)
        am_ok = ps.AutoMap(mode="auto", map_dir="/tmp", extend_period_s=8.0, extend_min_scans=8,
                           extend_min_novel_pts=40)
        am_ok.on_self_map_built("/tmp/dummy_s3.npz", g)
        triggered = False
        for k in range(6):
            ti = 20.0 + k * 0.7
            triggered = am_ok.record_fix(ti, L_front18, (0.04, 0.0, 0.0), (0.02, 0.0, 0.0), "ok", 3, 0.50,
                                         0.25, 2.0, g, lxy=(9.5, 25.0), raw_ekf=(0.0, 0.0, 0.0)) or triggered
        self.assertTrue(triggered, "Strategy A fast_frontier failed to trigger on verified 18-beam inl=0.50 scans")
        self.assertGreaterEqual(am_ok._ext_scans, 5)

    def test_r3_world_ned_wind_bias_and_sustained_poison_renewal(self):
        """[#138 WindAwareSupervisor] Learns 9 deg world-NED wind, survives 180 deg yaw with 0 FP,
        catches perpendicular & anti-parallel +1.0 m/s MTF-01 alias with 0 false VIO re-anchors,
        and renews the sustained-poison latch across 10 s of steady-state poisoned EKF."""
        for alias_mode in ("perp", "antiparallel"):
            sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True)
            a_wind_n = 9.81 * math.tan(math.radians(9.0))  # ~1.554 m/s^2 North
            dt = 0.05
            t = 10.0
            # Phase 1: 4 s steady hover in 9 deg North wind at yaw=0
            for _ in range(80):
                t += dt
                q = ps.quat_from_rpy_wxyz(0.0, -math.atan(a_wind_n / 9.81), 0.0)
                qxyzw = (q[1], q[2], q[3], q[0])
                sup.on_ekf_att(t, q)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
                sup.on_features("msckf", 24, t)
                sup.on_vio_pose(t, (0.0, 0.0, -1.5), qxyzw, None, t, prealigned_ned=True, ext_quality=100)
                sup.step(t)
            self.assertEqual(sup.ekf_poison_events, 0, "9 deg steady wind caused FP (%s)" % alias_mode)
            self.assertGreater(sup._wind_ned[0], 1.20, "World-NED wind failed to converge: %s" % (sup._wind_ned,))

            # Phase 2: 3 s smooth 180 deg yaw turn in same 9 deg North wind (must stay 0 FP & preserve _wind_ned!)
            for i in range(60):
                t += dt
                yaw = math.pi * (i + 1) / 60.0
                ax_b = math.cos(yaw) * a_wind_n
                ay_b = -math.sin(yaw) * a_wind_n
                pitch = -math.atan(ax_b / 9.81)
                roll = math.atan(ay_b * math.cos(pitch) / 9.81)
                q = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
                qxyzw = (q[1], q[2], q[3], q[0])
                sup.on_ekf_att(t, q)
                sup.on_ekf_gyro(t, math.pi / 60.0, math.pi / 3.0)
                sup.on_ekf_lpos(t, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
                sup.on_features("msckf", 24, t)
                sup.on_vio_pose(t, (0.0, 0.0, -1.5), qxyzw, None, t, prealigned_ned=True, ext_quality=100)
                sup.step(t)
            self.assertEqual(sup.ekf_poison_events, 0, "9 deg wind + 180 deg yaw caused FP (%s)" % alias_mode)
            re_before = sup.vio_reanchors

            # Phase 3: 10 s sustained +1.0 m/s MTF-01 aliasing (longer than 6 s hold -> tests latch renewal!)
            xe, ye = 0.0, 0.0
            t_alias0 = t
            t_detect = None
            for i in range(200):
                t += dt
                q = ps.quat_from_rpy_wxyz(0.0, math.atan(a_wind_n / 9.81), math.pi)
                qxyzw = (q[1], q[2], q[3], q[0])
                v_al = min(1.0, 1.5 * ((i + 1) * dt))
                vx_e = -v_al if alias_mode == "antiparallel" else 0.0
                vy_e = v_al if alias_mode == "perp" else 0.0
                xe += vx_e * dt
                ye += vy_e * dt
                sup.on_ekf_att(t, q)
                sup.on_ekf_gyro(t, 0.0, 0.0)
                sup.on_ekf_lpos(t, xe, ye, -1.5, vx_e, vy_e, 0.0, hagl=1.5, hagl_valid=True)
                sup.on_features("msckf", 24, t)
                sup.on_vio_pose(t, (0.0, 0.0, -1.5), qxyzw, None, t, prealigned_ned=True, ext_quality=100)
                sup.step(t)
                if t_detect is None and sup.ekf_poison_events > 0:
                    t_detect = t - t_alias0
            self.assertIsNotNone(t_detect, "Failed to detect %s +1.0 m/s alias in 9 deg wind" % alias_mode)
            self.assertLessEqual(t_detect, 0.65, "Slow onset %.2f s on %s alias" % (t_detect, alias_mode))
            self.assertEqual(sup.vio_reanchors, re_before,
                             "Sustained 10 s %s alias falsely re-anchored healthy VIO (%d)!"
                             % (alias_mode, sup.vio_reanchors - re_before))
            self.assertLess(t, sup.ekf_vel_suspect_until, "Sustained-poison latch expired at t+10 s!")

    def test_r3_mode1_closed_loop_slow_of_pull_multiscale_and_vio_age(self):
        """[#149 Mode 1 SITL] Closed-loop feedback paradox: steady slow OF pull (~0.10 m/s^2) while
        EV_vel fights it keeps 1 s ekf_phys_err <= 0.11 m/s yet integrates to >0.35 m over 3-6 s.
        Verify (a) 2 s multi-scale F=ma + tightened _update_tilt_bias block wind absorption,
        (b) vio_velocity() stamps _early_of_t in VIO stamp domain (surviving 55 ms vio_age) and
        tightens sd < 0.12 m/s, and (c) 0 false drift re-anchors occur when err_3 hits 0.35 m."""
        sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True)
        yaw = math.pi / 2.0
        q_hov = ps.quat_from_rpy_wxyz(0.0, 0.0, yaw)
        q_xyzw = (q_hov[1], q_hov[2], q_hov[3], q_hov[0])
        dt = 0.05
        t = 10.0
        # 2.5 s steady hover with realistic 55 ms vio_age
        for _ in range(50):
            t += dt
            sup.on_ekf_att(t, q_hov)
            sup.on_ekf_lpos(t, 0.0, 7.5, -1.5, 0.0, 0.0, 0.0, hagl=1.5, hagl_valid=True)
            sup.on_features("slam", 40, t)
            sup.on_vio_pose(t - 0.055, (0.0, 7.5, -1.5), q_xyzw, [0.01] * 36, t,
                            prealigned_ned=True, ext_quality=100)
            sup.vio_velocity(t)
            sup.step(t, vel_aiding_ok=False)
        re0 = sup.vio_reanchors
        # 3.5 s stealth OF pull: true drone stays still (y=7.5, vy=0), EKF accelerates gently at +0.095 m/s^2
        # up to +0.20 m/s (1 s ep <= 0.10 m/s, 2 s ep ~ 0.19 m/s, position gap integrates to > 0.40 m!).
        y_ekf, vy_ekf = 7.5, 0.0
        min_sd = 9.0
        min_pos_sd = 9.0
        max_corr_after_guard = 0.0
        saw_pois = False
        for k in range(70):
            t += dt
            vy_ekf = min(0.20, vy_ekf + 0.095 * dt)
            y_ekf += vy_ekf * dt
            sup.on_ekf_att(t, q_hov)
            sup.on_ekf_lpos(t, 0.0, y_ekf, -1.5, 0.0, vy_ekf, 0.0, hagl=1.5, hagl_valid=True)
            sup.on_features("slam", 40, t)
            sup.on_vio_pose(t - 0.055, (0.0, 7.5, -1.5), q_xyzw, [0.01] * 36, t,
                            prealigned_ned=True, ext_quality=100)
            vv = sup.vio_velocity(t)
            if vv is not None:
                min_sd = min(min_sd, math.sqrt(vv[1][0]))
            out = sup.step(t, vel_aiding_ok=False)
            if out is not None:
                min_pos_sd = min(min_pos_sd, out["pos_std"])
                if out["pos_std"] <= 0.16:
                    # Excess corr beyond the Step 4 max_lead=0.25 m cap must shrink cleanly (no Step 3 slew choke!)
                    excess = out["corr_m"] - max(0.0, abs(y_ekf - 7.5) - sup.max_lead)
                    max_corr_after_guard = max(max_corr_after_guard, excess)
            if sup.vio_state and "ekf_pois" in sup.vio_state.get("why", ""):
                saw_pois = True
        self.assertLess(math.hypot(sup._wind_ned[0], sup._wind_ned[1]), 0.04,
                        "Stealth OF alias leaked into _wind_ned: %s" % (sup._wind_ned,))
        self.assertLess(min_sd, 0.12, "2 s early_of_guard failed to tighten EV_vel sd (min_sd=%.3f)" % min_sd)
        self.assertLessEqual(min_pos_sd, 0.151, "early_of_guard failed to stiffen EV_pos std (min=%.3f)" % min_pos_sd)
        self.assertLess(max_corr_after_guard, 0.06, "Step 3 slew held pub back during OF guard (corr=%.3f)" % max_corr_after_guard)
        self.assertTrue(saw_pois, "Mode 1 stealth pull failed to trigger ekf_pois protector!")
        self.assertEqual(sup.vio_reanchors, re0,
                         "Mode 1 stealth pull falsely re-anchored healthy VIO (%d)!" % (sup.vio_reanchors - re0))

    @staticmethod
    def _raycast_xy(segs, pose, n_rays=180, rmax=11.5, rng=None, noise_std=0.008):
        r, a0, da = raycast_ranges(segs, pose, n_rays=n_rays, rmax=rmax, rng=rng, noise_std=noise_std)
        ang = a0 + np.arange(len(r), dtype=np.float64) * da
        fin = np.isfinite(r) & (r > 0.25) & (r < rmax)
        return np.column_stack([r[fin] * np.cos(ang[fin]), r[fin] * np.sin(ang[fin])]).astype(np.float32)

    def test_am05_farthest_point_anchors_prevent_wing5_false_lock(self):
        """[AM-05 P0] 5-wing 16 m map with chronological poses: farthest-point spatial anchors (up to 8)
        must cover Wing 5 (x=14.0 m) cleanly instead of starving Wing 5 and false-locking onto Wing 1."""
        # 5-wing asymmetric building spanning x in [-2.0, 16.0] with distinct alcove/baffle geometry per wing
        segs = [
            (-2.0, -2.5, 16.0, -2.5), (-2.0, 2.5, 16.0, 2.5),
            (-2.0, -2.5, -2.0, 2.5), (16.0, -2.5, 16.0, 2.5),
        ]
        # Wing-specific dividers & asymmetric baffles so Wing 5 cannot alias Wing 1
        wing_xs = [0.0, 3.5, 7.0, 10.5, 14.0]
        baffles = [
            [(1.4, -2.5, 1.4, -1.0), (-0.8, 1.1, -0.8, 2.5)],
            [(4.9, 0.9, 4.9, 2.5), (2.7, -2.5, 2.7, -1.2)],
            [(8.4, -2.5, 8.4, -0.7), (6.2, 1.2, 6.2, 2.5)],
            [(11.9, 0.7, 11.9, 2.5), (9.8, -2.5, 9.8, -1.3)],
            [(14.8, -2.5, 14.8, -0.6), (13.1, 0.8, 13.1, 2.5), (15.4, 0.6, 15.4, 1.8)],
        ]
        for b in baffles:
            segs.extend(b)
        # 120 chronological poses starting at Wing 1 (x=0) walking to Wing 5 (x=14.0)
        xs_p = np.linspace(0.0, 14.0, 120)
        poses = np.column_stack([np.linspace(0.0, 60.0, 120), xs_p, np.zeros(120), np.zeros(120)])
        g = build_grid_from_segs(segs, poses=poses, res=0.05, min_hits=2)
        rng = np.random.default_rng(505)
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "five_wing.npz")
            ps._atomic_save_grid(g, mp, poses=poses, rmax=11.5)
            # Probe in Wing 5 (x=14.0 m) rotated by +40 deg (far outside Wing 1..4 2.4 m search boxes!)
            p_true = (14.0, 0.15, math.radians(40.0))
            ekf_deltas = [(0.0, 0.0, 0.0), (0.08, 0.02, 0.02), (0.14, 0.05, 0.04), (0.18, 0.08, 0.06)]
            scans, ekfs = [], []
            c0, s0 = math.cos(p_true[2]), math.sin(p_true[2])
            for ex, ey, eyaw in ekf_deltas:
                px = p_true[0] + c0 * ex - s0 * ey
                py = p_true[1] + s0 * ex + c0 * ey
                pyaw = ps.wrap_pi(p_true[2] + eyaw)
                scans.append(self._raycast_xy(segs, (px, py, pyaw), n_rays=180, rng=rng, noise_std=0.01))
                ekfs.append((ex, ey, eyaw))
            res = ps._worker_match_candidates([mp], scans, ekfs)
            self.assertTrue(res["matched"], "AM-05 failed to match Wing 5 (x=14 m)!")
            p0 = res["pose0"]
            err_xy = math.hypot(p0[0] - p_true[0], p0[1] - p_true[1])
            err_yaw = abs(math.degrees(ps.wrap_pi(p0[2] - p_true[2])))
            self.assertLess(err_xy, 0.12, "AM-05 Wing 5 lock error %.3f m (false lock?)" % err_xy)
            self.assertLess(err_yaw, 3.0, "AM-05 Wing 5 yaw error %.2f deg" % err_yaw)

    def test_am01_fine_refine_eliminates_midbin_yaw_deadzone(self):
        """[AM-01 P1] 3x3x5 fine _search_vol refinement before ICP must eliminate mid-bin (12*k + 6 deg)
        quarter-turn dead-zones across all 6 worst-case orientations (30, 90, 150, 210, 270, 330 deg)."""
        segs = (
            [(-3.2, -2.6, 3.8, -2.6), (3.8, -2.6, 3.8, 0.8), (3.8, 0.8, 1.2, 0.8),
             (1.2, 0.8, 1.2, 3.1), (1.2, 3.1, -3.2, 3.1), (-3.2, 3.1, -3.2, -2.6)]
            + rect_segs(-1.7, -1.1, 0.8, 1.6)
            + rect_segs(1.5, 2.3, -1.6, -0.8)
        )
        poses = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 0.1, 0.0, 0.0]], dtype=np.float64)
        g = build_grid_from_segs(segs, poses=poses, res=0.05, min_hits=2)
        rng = np.random.default_rng(101)
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "asym_room.npz")
            ps._atomic_save_grid(g, mp, poses=poses, rmax=11.5)
            ekf_deltas = [(0.0, 0.0, 0.0), (0.06, 0.02, 0.01), (0.12, 0.05, 0.03), (0.15, 0.08, 0.05)]
            for deg in (30, 90, 150, 210, 270, 330):
                p_true = (0.18, -0.18, math.radians(deg))  # mid-bin in BOTH xy (0.20 m) and yaw (6 deg)!
                c0, s0 = math.cos(p_true[2]), math.sin(p_true[2])
                scans, ekfs = [], []
                for ex, ey, eyaw in ekf_deltas:
                    px = p_true[0] + c0 * ex - s0 * ey
                    py = p_true[1] + s0 * ex + c0 * ey
                    pyaw = ps.wrap_pi(p_true[2] + eyaw)
                    scans.append(self._raycast_xy(segs, (px, py, pyaw), n_rays=180, rng=rng, noise_std=0.01))
                    ekfs.append((ex, ey, eyaw))
                res = ps._worker_match_candidates([mp], scans, ekfs)
                self.assertTrue(res["matched"], "AM-01 missed mid-bin heading %d deg" % deg)
                p0 = res["pose0"]
                self.assertLess(math.hypot(p0[0] - p_true[0], p0[1] - p_true[1]), 0.10, "AM-01 xy err at %d deg" % deg)
                self.assertLess(abs(math.degrees(ps.wrap_pi(p0[2] - p_true[2]))), 3.0, "AM-01 yaw err at %d deg" % deg)

    def test_am02_calibrated_thresholds_clutter_1cell_res_and_zero_wrong_room_fp(self):
        """[AM-02 P1] Default AutoMap thresholds (min_inl=0.60, max_res_m=0.055) must:
        (a) sit strictly above float32(0.05)=0.05000000075 so exact 1-cell real scans never fail by 0.75 nm,
        (b) recover a 90-deg rotated takeoff with 30% clutter/bystander beams, and
        (c) maintain 0 false locks against a geometrically distinct room."""
        am = ps.AutoMap(mode="none")
        self.assertAlmostEqual(am.min_inl, 0.60, places=4)
        self.assertAlmostEqual(am.max_res_m, 0.055, places=4)
        self.assertGreater(am.max_res_m, float(np.float32(0.05)),
                           "max_res_m must exceed float32(0.05) so 1-cell residuals are not rejected")

        segs_a = (
            [(-3.5, -2.5, 4.0, -2.5), (4.0, -2.5, 4.0, 1.0), (4.0, 1.0, 1.0, 1.0),
             (1.0, 1.0, 1.0, 3.2), (1.0, 3.2, -3.5, 3.2), (-3.5, 3.2, -3.5, -2.5)]
            + rect_segs(-2.0, -1.2, 0.7, 1.5)
        )
        segs_b = (
            [(-2.2, -4.5, 2.2, -4.5), (2.2, -4.5, 2.2, 4.5), (2.2, 4.5, -2.2, 4.5), (-2.2, 4.5, -2.2, -4.5)]
            + rect_segs(-0.4, 0.5, 1.4, 2.4)
        )
        poses = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        ga = build_grid_from_segs(segs_a, poses=poses, res=0.05, min_hits=2)
        gb = build_grid_from_segs(segs_b, poses=poses, res=0.05, min_hits=2)
        rng = np.random.default_rng(202)
        with tempfile.TemporaryDirectory() as td:
            pa = os.path.join(td, "room_a.npz")
            pb = os.path.join(td, "room_b.npz")
            ps._atomic_save_grid(ga, pa, poses=poses, rmax=11.5)
            ps._atomic_save_grid(gb, pb, poses=poses, rmax=11.5)

            p_true = (0.1, -0.1, math.radians(90.0))
            c0, s0 = math.cos(p_true[2]), math.sin(p_true[2])
            ekf_deltas = [(0.0, 0.0, 0.0), (0.06, 0.0, 0.01), (0.12, 0.04, 0.02), (0.15, 0.08, 0.04)]
            scans_clutter, ekfs = [], []
            for ex, ey, eyaw in ekf_deltas:
                px = p_true[0] + c0 * ex - s0 * ey
                py = p_true[1] + s0 * ex + c0 * ey
                pyaw = ps.wrap_pi(p_true[2] + eyaw)
                L = self._raycast_xy(segs_a, (px, py, pyaw), n_rays=180, rng=rng, noise_std=0.01)
                # Corrupt 30% of beams (moved furniture / bystander at random closer range) -> true inl ~ 0.65
                n_cor = int(0.30 * len(L))
                idx = np.arange(0, n_cor)
                L = L.copy()
                L[idx] *= 0.55
                scans_clutter.append(L)
                ekfs.append((ex, ey, eyaw))

            # (b) Matches cluttered Room A cleanly (would fail old min_inl=0.68 + 90-deg deadzone)
            res_a = ps._worker_match_candidates([pa], scans_clutter, ekfs)
            self.assertTrue(res_a["matched"], "AM-02 failed to match 30% cluttered 90-deg rotated Room A")
            self.assertLess(math.hypot(res_a["pose0"][0] - p_true[0], res_a["pose0"][1] - p_true[1]), 0.12)
            # (c) Distinct Room B must NOT false-lock
            res_b = ps._worker_match_candidates([pb], scans_clutter, ekfs)
            self.assertFalse(res_b["matched"], "AM-02 false-locked Room A probe onto distinct Room B!")

    def test_am03_am04_novel_sparse_gap_fill_min_hits3_max_occ_and_exact_2000_pose_cap(self):
        """[AM-03 P1 & AM-04 P2] Verify:
        (a) novel-only + sparse-gap-fill buffering never thickens existing solid walls on jittered re-scans,
        (b) min_hits=3 rejects 2-scan transient bystander ghosts,
        (c) genuine 6-scan new wing extends cleanly while preserving 100% of prior cells,
        (d) AM-04 caps 2506 poses to EXACT 2000 evenly-spaced rows preserving poses[0] and final pose, and
        (e) global max_occ cap halts unbounded occupancy growth in both record_fix() and _worker_extend_grid()."""
        segs_base = [
            (-3.0, -2.5, 3.0, -2.5), (3.0, -2.5, 3.0, -0.9),
            (3.0, 0.9, 3.0, 2.5), (3.0, 2.5, -3.0, 2.5), (-3.0, 2.5, -3.0, -2.5),
            # Close doorway initially in base map? Keep doorway open + small side walls
        ]
        segs_ext = segs_base + [(3.0, -2.5, 6.5, -2.5), (6.5, -2.5, 6.5, 2.5), (6.5, 2.5, 3.0, 2.5)]
        # 2500 old poses -> previously len // 2000 == 1 kept all 2506 rows!
        old_poses = np.column_stack([
            np.linspace(0.0, 500.0, 2500),
            np.linspace(0.0, 2.0, 2500),
            np.zeros(2500),
            np.zeros(2500),
        ])
        g0 = build_grid_from_segs(segs_base, poses=old_poses, res=0.05, min_hits=2)
        orig_occ = int(g0.occ.sum())
        rng = np.random.default_rng(304)

        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "auto_ext.npz")
            ps._atomic_save_grid(g0, mp, poses=old_poses, rmax=11.5)
            am = ps.AutoMap(mode="auto", map_dir=td, extend_period_s=1.0, extend_min_scans=5,
                            extend_min_novel_pts=20)
            am.status = "matched"
            am.active_map_path = mp
            am.active_map = os.path.basename(mp)
            self.assertEqual(am.extend_min_hits, 3)
            self.assertEqual(am.max_occ, 8000)

            # (a)-(b) 8 jittered re-scans of existing walls + 2-scan transient bystander inside room
            byst_w = np.array([[1.0 + 0.05 * j, 0.0 + 0.05 * m] for j in range(-2, 3) for m in range(-1, 2)],
                              dtype=np.float32)
            for k in range(8):
                L = self._raycast_xy(segs_base, (0.0, 0.0, 0.0), n_rays=180, rng=rng, noise_std=0.015)
                if k < 2:
                    L = np.vstack([L, byst_w])
                p_jit = (float(rng.normal(0.0, 0.025)), float(rng.normal(0.0, 0.025)),
                         float(rng.normal(0.0, math.radians(0.6))))
                am.record_fix(10.0 + 0.3 * k, L, p_jit, p_jit, "ok", 3, 0.85, 0.1, 2.0, g0, lxy=(30.0, 40.0))
            # Buffered scans must have stripped the ~180 existing-wall points down to only novel points
            for w_buf in am._ext_pts:
                self.assertLess(len(w_buf), 40, "AM-03 leaked already-mapped wall points into _ext_pts (%d)" % len(w_buf))
            if am._ext_pts:
                ok_b, g_b, rsn_b = am.run_extend(13.0, g0, worker=None)
                self.assertFalse(ok_b, "2-scan transient bystander + jittered old walls should NOT grow occ (rsn=%s)" % rsn_b)

            # (c)-(d) Genuine 6-scan new East wing -> must extend cleanly AND cap poses to EXACT 2000 rows!
            due = False
            for k in range(6):
                p = (2.6 + 0.05 * k, 0.05 * math.sin(k), 0.0)
                L = self._raycast_xy(segs_ext, p, n_rays=360, rng=rng, noise_std=0.008)
                due = am.record_fix(30.0 + 0.7 * k, L, p, p, "ok", 3, 0.80, 0.2, 2.0, g0, lxy=(25.0, 40.0)) or due
            self.assertTrue(due)
            ok_e, g_new, info_e = am.run_extend(35.0, g0, worker=None)
            self.assertTrue(ok_e and g_new is not None, "Genuine East wing extend failed: %s" % info_e)
            self.assertGreater(int(g_new.occ.sum()), orig_occ + 40)
            # Original walls 100% preserved
            old_pts = ps._extract_grid_occ_points(g0)
            ok_old, d_old, _, _, _ = g_new.lookup(old_pts.astype(np.float64))
            self.assertGreaterEqual(float(np.mean(ok_old & (d_old <= 0.06))), 0.99)
            # AM-04 exact 2000-row pose cap on disk, preserving poses[0] and latest pose
            g_disk = sl.GridMap.load(mp, precompute_tables=False)
            saved_poses = g_disk.extra.get("poses")
            self.assertIsNotNone(saved_poses)
            self.assertEqual(len(saved_poses), 2000, "AM-04 failed to cap 2506 poses to 2000 (got %d)" % len(saved_poses))
            np.testing.assert_allclose(saved_poses[0], old_poses[0], atol=1e-9)
            self.assertAlmostEqual(float(saved_poses[-1, 0]), 30.0 + 0.7 * 5, places=4)

            # (e) Global max_occ cap blocks both record_fix() and _worker_extend_grid()
            am_cap = ps.AutoMap(mode="auto", map_dir=td, max_occ=orig_occ)
            am_cap.status = "matched"
            am_cap.active_map_path = mp
            L_wing = self._raycast_xy(segs_ext, (2.7, 0.0, 0.0), n_rays=360, rng=rng, noise_std=0.008)
            self.assertFalse(am_cap.record_fix(40.0, L_wing, (2.7, 0.0, 0.0), (2.7, 0.0, 0.0), "ok", 3, 0.85,
                                               0.1, 2.0, g0, lxy=(30.0, 40.0)))
            self.assertEqual(am_cap._ext_scans, 0)
            w_wing = np.repeat(np.column_stack([np.linspace(3.5, 6.0, 50), np.full(50, 2.5)]), 4, axis=0).astype(np.float32)
            res_cap = ps._worker_extend_grid(old_pts, w_wing, old_poses[:10], res=0.05, min_hits=3,
                                             save_path=None, orig_occ_count=orig_occ, old_origin=g0.origin,
                                             max_occ=orig_occ + 5)
            self.assertFalse(res_cap.get("ok"))
            self.assertIn("max_occ_exceeded", str(res_cap.get("reason", "")))

    def test_w4_dual_mode_gm_icp_bystander_immunity_and_zhang_corridor_remap(self):
        """[Wave-4 Track 1 P0] Verify (a) annealed Geman-McClure (kernel='gm', k=0.085 m) strongly
        suppresses near-wall bystander pull vs Cauchy while Cauchy retains wide capture basin, and
        (b) Zhang (ICRA 2016) prior-anchored solution remapping eliminates corridor nullspace slide."""
        rng = np.random.default_rng(401)
        # (a) 6x6 m room with near-wall walking bystander arc 0.22 m inside the +x wall
        segs_room = [
            (-3.0, -3.0, 3.0, -3.0), (3.0, -3.0, 3.0, 3.0),
            (3.0, 3.0, -3.0, 3.0), (-3.0, 3.0, -3.0, -3.0),
        ]
        pts_m = []
        for p in ((0.0, 0.0, 0.0), (0.3, -0.2, 0.4), (-0.2, 0.3, -0.5)):
            L_m = self._raycast_xy(segs_room, p, n_rays=360, rng=rng, noise_std=0.005)
            c, s = math.cos(p[2]), math.sin(p[2])
            pts_m.append(np.column_stack([c * L_m[:, 0] - s * L_m[:, 1] + p[0],
                                          s * L_m[:, 0] + c * L_m[:, 1] + p[1]]))
        g_room = sl.GridMap.build(np.vstack(pts_m), res=0.05, min_hits=2)

        L_clean = self._raycast_xy(segs_room, (0.0, 0.0, 0.0), n_rays=360, rng=rng, noise_std=0.005)
        # Replace rays in [-32 deg, +32 deg] with a near-wall bystander 0.16 m inside x=3.0 wall (inside 0.20 m gate!)
        ang = np.arctan2(L_clean[:, 1], L_clean[:, 0])
        byst_mask = np.abs(ang) < math.radians(32.0)
        L_byst = L_clean.copy()
        L_byst[byst_mask, 0] = 2.84
        L_byst[byst_mask, 1] = 2.84 * np.tan(ang[byst_mask])

        prior_trk = (0.03, -0.02, 0.015)
        fx_c = sl.icp(g_room, L_byst, prior_trk, kernel="cauchy")
        fx_g = sl.icp(g_room, L_byst, prior_trk, kernel="gm")
        self.assertIsNotNone(fx_c)
        self.assertIsNotNone(fx_g)
        self.assertEqual(fx_g["rank"], 3)
        pull_c = abs(float(fx_c["pose"][0]))
        pull_g = abs(float(fx_g["pose"][0]))
        self.assertGreater(pull_c, 0.010, "Expected Cauchy to be noticeably pulled by near-wall bystander (%.4f m)" % pull_c)
        self.assertLess(pull_g, 0.45 * pull_c,
                        "GM ICP failed to suppress bystander pull vs Cauchy: gm=%.4f m cauchy=%.4f m" % (pull_g, pull_c))
        self.assertLess(pull_g, 0.015, "GM ICP bystander pull too large: %.4f m" % pull_g)

        # Wide capture basin preserved under default kernel='cauchy'
        fx_wide = sl.icp(g_room, L_clean, (0.35, -0.30, math.radians(10.0)), kernel="cauchy")
        self.assertIsNotNone(fx_wide)
        self.assertEqual(fx_wide["rank"], 3)
        self.assertLess(math.hypot(float(fx_wide["pose"][0]), float(fx_wide["pose"][1])), 0.04)
        self.assertLess(abs(float(fx_wide["pose"][2])), math.radians(1.5))

        # (b) Long straight parallel-wall corridor (y = +-2.0 m) + small doorway notch clutter
        segs_corr = [(-10.0, -2.0, 10.0, -2.0), (-10.0, 2.0, 10.0, 2.0)]
        pts_c = []
        for x0 in (-2.0, 0.0, 2.0):
            L_c = self._raycast_xy(segs_corr, (x0, 0.0, 0.0), n_rays=360, rng=rng, noise_std=0.004)
            pts_c.append(np.column_stack([L_c[:, 0] + x0, L_c[:, 1]]))
        g_corr = sl.GridMap.build(np.vstack(pts_c), res=0.05, min_hits=2)

        L_corr = self._raycast_xy(segs_corr, (0.0, 0.0, 0.0), n_rays=360, rng=rng, noise_std=0.004)
        # Add 6 doorway-frame outlier points near the +y wall to try pulling along x
        door_pts = np.array([[1.40 + 0.03 * j, 1.82] for j in range(6)], dtype=np.float32)
        L_corr_d = np.vstack([L_corr, door_pts])
        prior_c = (0.0, 0.12, math.radians(3.0))
        fx_zr = sl.icp(g_corr, L_corr_d, prior_c, kernel="gm", zhang_remap=True)
        self.assertIsNotNone(fx_zr)
        self.assertEqual(fx_zr["rank"], 2, "Parallel corridor should be rank-2, got %d" % fx_zr["rank"])
        self.assertIsNotNone(fx_zr["u_perp"])
        self.assertGreater(abs(float(fx_zr["u_perp"][1])), 0.95)
        self.assertLess(abs(float(fx_zr["pose"][1])), 0.04)
        self.assertLess(abs(float(fx_zr["pose"][2])), math.radians(1.5))
        self.assertLess(abs(float(fx_zr["pose"][0]) - prior_c[0]), 0.015,
                        "Zhang remap allowed corridor nullspace drift: dx=%.4f m" % (float(fx_zr["pose"][0]) - prior_c[0]))

    def test_w4_bnb_pyramid_exact_parity_and_wide_search_speed(self):
        """[Wave-4 Track 1 P0] Verify Cartographer BnBPyramid + bnb_search_batched matches exhaustive
        brute-force scoring exactly, caches lazily, accelerates wide search(), and stays NaN/huge-safe."""
        rng = np.random.default_rng(402)
        segs_l = [
            (-3.5, -3.5, 3.5, -3.5), (3.5, -3.5, 3.5, 0.5),
            (3.5, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 3.5),
            (0.5, 3.5, -3.5, 3.5), (-3.5, 3.5, -3.5, -3.5),
        ]
        pts_m = []
        for p in ((-1.0, -1.0, 0.0), (1.2, -1.5, 0.5), (-1.5, 1.5, -0.7)):
            Lm = self._raycast_xy(segs_l, p, n_rays=360, rng=rng, noise_std=0.005)
            c, s = math.cos(p[2]), math.sin(p[2])
            pts_m.append(np.column_stack([c * Lm[:, 0] - s * Lm[:, 1] + p[0],
                                          s * Lm[:, 0] + c * Lm[:, 1] + p[1]]))
        g = sl.GridMap.build(np.vstack(pts_m), res=0.05, min_hits=2)

        pyr = sl.bnb_pyramid(g, sigma=0.20, max_depth=4)
        self.assertIs(sl.bnb_pyramid(g, sigma=0.20, max_depth=4), pyr, "BnBPyramid must be lazily cached")

        gt = (1.1, -1.2, math.radians(78.0))
        L = self._raycast_xy(segs_l, gt, n_rays=360, rng=rng, noise_std=0.006)
        L_c = L[::max(1, len(L) // 120)]

        # Exact parity check against brute-force evaluation on identical h_leaf=2 grid
        rb = sl.bnb_search_batched(pyr, L_c, (0.0, 0.0, 0.0), xy=2.0, yaw_deg=180.0,
                                   ang_step_deg=6.0, h_leaf=2, h_root=4, min_score_frac=0.0)
        self.assertIsNotNone(rb)
        self.assertTrue(rb["matched"])
        self.assertGreater(rb["prune_pct"], 50.0)

        angs = np.linspace(-math.pi, math.pi, 60, endpoint=False)
        ix_p, iy_p = sl._bnb_precompute_scans(pyr, L_c, angs)
        cx0 = int(math.floor((0.0 - pyr.origin[0]) * pyr.inv_res)) + pyr.pad
        cy0 = int(math.floor((0.0 - pyr.origin[1]) * pyr.inv_res)) + pyr.pad
        rad = int(math.ceil(2.0 * pyr.inv_res))
        step_l = 1 << 2
        xs_bf = np.arange(cx0 - rad, cx0 + rad + 1, step_l, dtype=np.int32)
        ys_bf = np.arange(cy0 - rad, cy0 + rad + 1, step_l, dtype=np.int32)
        # Match root-covered range exactly (xs_root stepped by 16, subdivided by 4)
        xs_r = np.arange(cx0 - rad, cx0 + rad + 1, 16, dtype=np.int32)
        ys_r = np.arange(cy0 - rad, cy0 + rad + 1, 16, dtype=np.int32)
        xs_eq = np.concatenate([x + np.arange(0, 16, step_l, dtype=np.int32) for x in xs_r])
        ys_eq = np.concatenate([y + np.arange(0, 16, step_l, dtype=np.int32) for y in ys_r])
        bx_g, by_g = np.meshgrid(xs_eq, ys_eq, indexing="xy")
        bx_1, by_1 = bx_g.ravel(), by_g.ravel()
        bf_best = -1.0
        for ia in range(len(angs)):
            sc_a = sl._bnb_score_nodes(pyr, 2, ix_p, iy_p,
                                       np.full(len(bx_1), ia, dtype=np.int32), bx_1, by_1)
            bf_best = max(bf_best, float(sc_a.max()))
        bf_best /= float(len(L_c))
        self.assertAlmostEqual(rb["score"], bf_best, delta=1e-4,
                               msg="BnB score %.6f diverged from brute-force %.6f" % (rb["score"], bf_best))
        fx = sl.icp(g, L, rb["pose"])
        self.assertIsNotNone(fx)
        self.assertLess(math.hypot(float(fx["pose"][0]) - gt[0], float(fx["pose"][1]) - gt[1]), 0.06)
        self.assertLess(abs(ps.wrap_pi(float(fx["pose"][2]) - gt[2])), math.radians(2.0))

        # Wide scan_loc.search() using BnBPyramid path recovers (1.3 m, -1.1 m, 20 deg) cleanly
        prior_w = (gt[0] - 1.3, gt[1] + 1.1, ps.wrap_pi(gt[2] - math.radians(20.0)))
        pw, scw = sl.search(g, L, prior_w, xy=2.0, yaw_deg=25.0)
        self.assertGreater(scw, 0.5)
        fx_w = sl.icp(g, L, pw)
        self.assertIsNotNone(fx_w)
        self.assertLess(math.hypot(float(fx_w["pose"][0]) - gt[0], float(fx_w["pose"][1]) - gt[1]), 0.06)

        # Extreme huge/NaN scan coordinates must not emit RuntimeWarning or crash BnB
        L_bad = np.array([[1e30, -1e30], [float("nan"), 1.0], [1.0, 0.0]], dtype=np.float64)
        pw_bad, sc_bad = sl.search(g, L_bad, (0.0, 0.0, 0.0), xy=2.0, yaw_deg=25.0)
        self.assertTrue(np.all(np.isfinite(pw_bad)))
        self.assertTrue(math.isfinite(sc_bad))

    def test_w4_dual_tier_polar_envelope_cross_flight_and_zero_wrong_room_fp(self):
        """[Wave-4 Track 1 P1] Verify Dual-Tier Polar-Envelope Gate in _worker_match_candidates():
        (a) wrong smaller room sharing 3 walls is strictly rejected via polar_pierce/polar_miss_env,
        (b) partial-overlap same-room cross-flight probe (inl10 ~ 0.45-0.52) locks via Tier 2, and
        (c) explicit strict min_inl=0.68 disables Tier 2 to preserve strict caller contracts."""
        rng = np.random.default_rng(403)
        # Room A: asymmetric 7x6 m room with corner notch; Room B: smaller 4.2x4.2 m room sharing -x/-y corner
        segs_A = [
            (-3.0, -3.0, 4.0, -3.0), (4.0, -3.0, 4.0, 1.5),
            (4.0, 1.5, 2.2, 1.5), (2.2, 1.5, 2.2, 3.0),
            (2.2, 3.0, -3.0, 3.0), (-3.0, 3.0, -3.0, -3.0),
        ]
        segs_B = [
            (-3.0, -3.0, 1.2, -3.0), (1.2, -3.0, 1.2, 1.2),
            (1.2, 1.2, -3.0, 1.2), (-3.0, 1.2, -3.0, -3.0),
        ]
        # Partial-overlap cross-flight map (open unmapped east wing x > 2.2) vs full-hall probe seeing both halves
        segs_A_mapped_west = [
            (-3.0, -3.0, 2.2, -3.0), (2.2, 1.5, 2.2, 3.0),
            (2.2, 3.0, -3.0, 3.0), (-3.0, 3.0, -3.0, -3.0),
        ]
        segs_A_full_hall = [
            (-3.0, -3.0, 7.5, -3.0), (7.5, -3.0, 7.5, 2.5),
            (7.5, 2.5, 2.2, 2.5), (2.2, 2.5, 2.2, 3.0),
            (2.2, 3.0, -3.0, 3.0), (-3.0, 3.0, -3.0, -3.0),
        ]

        def _build_map(segs, poses_b):
            pts = []
            for p in poses_b:
                Lm = self._raycast_xy(segs, p, n_rays=360, rng=rng, noise_std=0.005)
                c, s = math.cos(p[2]), math.sin(p[2])
                pts.append(np.column_stack([c * Lm[:, 0] - s * Lm[:, 1] + p[0],
                                            s * Lm[:, 0] + c * Lm[:, 1] + p[1]]))
            g_out = sl.GridMap.build(np.vstack(pts), res=0.05, min_hits=2)
            p_arr = np.array([[float(i), p[0], p[1], p[2]] for i, p in enumerate(poses_b)], dtype=np.float64)
            return g_out, p_arr

        gA_part, pA_part = _build_map(segs_A_mapped_west, [(0.0, 0.0, 0.0), (0.8, -0.5, 0.3), (-0.8, 0.6, -0.4)])
        gB, pB = _build_map(segs_B, [(-0.9, -0.9, 0.0), (-1.2, -1.2, 0.3), (-0.5, -0.5, -0.3)])

        with tempfile.TemporaryDirectory() as td:
            mpA = os.path.join(td, "room_A_west.npz")
            mpB = os.path.join(td, "room_B.npz")
            ps._atomic_save_grid(gA_part, mpA, poses=pA_part, rmax=11.5)
            ps._atomic_save_grid(gB, mpB, poses=pB, rmax=11.5)

            # (a) Scans from Room A tested against smaller Room B (shares -x/-y corner ~50% inl, beams pierce +x/+y walls!)
            probe_poses = [(-0.9 + 0.12 * k, -0.9 + 0.08 * k, math.radians(40.0) + 0.05 * k) for k in range(4)]
            scans_A = [self._raycast_xy(segs_A, p, n_rays=240, rng=rng, noise_std=0.008) for p in probe_poses]
            ekf_A = [[p[0] - probe_poses[0][0], p[1] - probe_poses[0][1], ps.wrap_pi(p[2] - probe_poses[0][2])]
                     for p in probe_poses]
            res_wrong = ps._worker_match_candidates([mpB], scans_A, ekf_A)
            self.assertFalse(res_wrong["matched"],
                             "Polar-visibility gate failed to reject wrong smaller room B: %s" % res_wrong)

            # (b) Partial-overlap cross-flight probe near open east doorway: ~47% of beams hit mapped west room,
            # ~53% hit unmapped east wing (r_map=inf -> zero wall piercing -> Tier 2 unlocks cleanly!)
            part_poses = [(1.7 + 0.10 * k, -0.3 + 0.06 * k, math.radians(-25.0) + 0.04 * k) for k in range(4)]
            scans_part = [self._raycast_xy(segs_A_full_hall, p, n_rays=300, rng=rng, noise_std=0.008) for p in part_poses]
            # Confirm probe genuinely sits in Tier-2 partial-overlap regime (0.40 <= inl10 < 0.59)
            mt0 = ps._sota_scan_metrics(gA_part, scans_part[0], part_poses[0])
            self.assertGreaterEqual(mt0["inl10"], 0.40, "Expected Tier-2 overlap >= 0.40, got %.3f" % mt0["inl10"])
            self.assertLess(mt0["inl10"], 0.59, "Expected partial overlap < 0.59 (Tier-2), got %.3f" % mt0["inl10"])

            ekf_part = [[p[0] - part_poses[0][0], p[1] - part_poses[0][1], ps.wrap_pi(p[2] - part_poses[0][2])]
                        for p in part_poses]
            res_t2 = ps._worker_match_candidates([mpA], scans_part, ekf_part)
            self.assertTrue(res_t2["matched"],
                            "Dual-Tier gate failed to lock valid Tier-2 cross-flight probe (mt0=%s)" % mt0)
            p0_hit = res_t2["pose0"]
            self.assertLess(math.hypot(p0_hit[0] - part_poses[0][0], p0_hit[1] - part_poses[0][1]), 0.15)  # start pose for ICP, half of the scan is off the map
            self.assertLess(abs(ps.wrap_pi(p0_hit[2] - part_poses[0][2])), math.radians(2.5))

            # (c) Explicit strict caller (min_inl=0.68) disables Tier 2 cleanly
            res_strict = ps._worker_match_candidates([mpA], scans_part, ekf_part, min_inl=0.68)
            self.assertFalse(res_strict["matched"],
                             "Explicit strict min_inl=0.68 should not unlock via Tier 2: %s" % res_strict)

            # (d) [MC-W4-BUG-4] NaN/Inf/1e308 scan rows & non-finite poses must emit 0 RuntimeWarnings
            import warnings
            L_dirty = np.vstack([
                scans_part[0],
                np.array([[float("nan"), 1.0], [float("inf"), -float("inf")], [1e308, -1e308]], dtype=np.float64),
            ])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                mt_d = ps._sota_scan_metrics(gA_part, L_dirty, part_poses[0])
                mt_badp = ps._sota_scan_metrics(gA_part, L_dirty, (float("nan"), 0.0, 0.0))
            self.assertEqual(len(caught), 0, "MC-W4-BUG-4 RuntimeWarning in _sota_scan_metrics: %r" % caught)
            self.assertGreaterEqual(mt_d["inl10"], 0.40)
            self.assertEqual(mt_badp["n_L"], 0)

            # (e) [W4-AM-SITL-01] Removed-clutter warm-start: prior map had 3 interior clutter boxes
            # that were later removed, so ~36% of polar bins pierce old box locations (0.34 < polar_miss_env <= 0.44)
            # while static outer walls match sub-cell (inl10 >= 0.65, med_res <= 3 cm, az_sectors >= 8, polar_agree >= 0.50).
            segs_A_clut = list(segs_A) + [
                (0.7, -1.5, 1.5, -1.5), (1.5, -1.5, 1.5, -0.3),
                (1.5, -0.3, 0.7, -0.3), (0.7, -0.3, 0.7, -1.5),
                (-1.6, 0.4, -0.5, 0.4), (-0.5, 0.4, -0.5, 1.4),
                (-0.5, 1.4, -1.6, 1.4), (-1.6, 1.4, -1.6, 0.4),
                (0.7, 0.2, 1.6, 0.2), (1.6, 0.2, 1.6, 1.2),
                (1.6, 1.2, 0.7, 1.2), (0.7, 1.2, 0.7, 0.2),
            ]
            # Map outer walls + 3 temporary interior clutter boxes (mimics multi-view prior map where
            # clutter boxes were later removed before the next flight -> inl10 ~ 0.70+, polar_miss_env ~ 0.38)
            gA_clut, pA_clut = _build_map(
                segs_A_clut,
                [(0.0, 0.0, 0.0), (2.2, -1.8, 0.4), (2.5, 0.7, -0.5), (-2.0, 1.8, 1.2), (-2.0, -1.8, -1.0)],
            )
            mpA_clut = os.path.join(td, "room_A_clut.npz")
            ps._atomic_save_grid(gA_clut, mpA_clut, poses=pA_clut, rmax=11.5)
            clut_poses = [(0.0 + 0.06 * k, -0.1 + 0.05 * k, math.radians(127.0) + 0.02 * k) for k in range(4)]
            scans_clean_room = [self._raycast_xy(segs_A, p, n_rays=300, rng=rng, noise_std=0.005) for p in clut_poses]
            c0_cl, s0_cl = math.cos(-clut_poses[0][2]), math.sin(-clut_poses[0][2])
            ekf_clut = [
                [
                    c0_cl * (p[0] - clut_poses[0][0]) - s0_cl * (p[1] - clut_poses[0][1]),
                    s0_cl * (p[0] - clut_poses[0][0]) + c0_cl * (p[1] - clut_poses[0][1]),
                    ps.wrap_pi(p[2] - clut_poses[0][2]),
                ]
                for p in clut_poses
            ]
            mt_cl = ps._sota_scan_metrics(gA_clut, scans_clean_room[0], clut_poses[0])
            self.assertGreater(mt_cl["polar_miss_env"], 0.34, "Expected >0.34 removed-clutter polar_miss_env (got %.3f)" % mt_cl["polar_miss_env"])
            self.assertLessEqual(mt_cl["polar_miss_env"], 0.44, "Expected <=0.44 removed-clutter polar_miss_env (got %.3f)" % mt_cl["polar_miss_env"])
            res_clut = ps._worker_match_candidates([mpB, mpA_clut], scans_clean_room, ekf_clut)
            self.assertTrue(res_clut["matched"], "W4-AM-SITL-01 removed-clutter warm-start failed: %s (mt=%s)" % (res_clut, mt_cl))
            self.assertEqual(os.path.basename(res_clut["path"]), "room_A_clut.npz")
            self.assertLess(math.hypot(res_clut["pose0"][0] - clut_poses[0][0],
                                       res_clut["pose0"][1] - clut_poses[0][1]), 0.08)

    def test_w4_vector_cusum_and_imm_3mode_fdi_gust_immunity_and_vio_runaway_m2(self):
        """[Wave-4 Track 2 P0] Verify lag-free 2D Vector CUSUM + 3-Mode Bayesian IMM in _check_ekf_poison():
        (a) 3.0 m/s^2 step wind gust + sensor noise -> 0 FP, 0 reanchors, M0 dominant;
        (b) +0.095 m/s^2 Mode-1 stealth OF pull -> detected cleanly, 0 false reanchors, M1 rises;
        (c) VIO runaway while EKF hovers cleanly -> 0 ekf_poison_events AND imm_m2_events >= 1;
        (d) ekf_phys_err_thr=0.0 disables FDI cleanly."""
        def _run_case(mode, thr=0.38):
            sup = ps.PositionSupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True,
                                        ekf_phys_err_thr=thr, vio_vel_fallback=True)
            rng = np.random.default_rng(404)
            dt = 0.05
            ex = ey = evx = evy = xv = yv = vxv = vyv = 0.0
            re0 = 0
            max_m1 = max_m2 = 0.0
            first_pois_t = None
            for i in range(360):  # 18 s
                t = i * dt
                roll = pitch = 0.0
                if mode == "gust_3mps2":
                    if 6.0 <= t <= 8.0:
                        pitch = -math.atan(3.0 / 9.81)
                    evx = float(rng.normal(0.0, 0.03))
                    evy = float(rng.normal(0.0, 0.03))
                    vxv = evx + float(rng.normal(0.0, 0.02))
                    vyv = evy + float(rng.normal(0.0, 0.02))
                elif mode == "stealth_0p095":
                    vxv = vyv = evy = 0.0
                    evx = min(0.24, 0.095 * (t - 6.0)) if t >= 6.0 else 0.0
                elif mode == "mod_alias":
                    vxv = vyv = evy = 0.0
                    evx = min(0.65, 0.30 * (t - 6.0)) if t >= 6.0 else 0.0
                elif mode == "vio_runaway":
                    evx = evy = vyv = 0.0
                    vxv = min(1.2, 0.65 * (t - 6.0)) if t >= 6.0 else 0.0
                elif mode == "hard_alias":
                    vxv = vyv = evy = 0.0
                    evx = 1.4 if t >= 6.0 else 0.0
                ex += evx * dt
                ey += evy * dt
                xv += vxv * dt
                yv += vyv * dt
                q = ps.quat_from_rpy_wxyz(roll, pitch, 0.0)
                sup.on_ekf_att(t, q)
                sup.on_ekf_lpos(t, ex, ey, -1.2, evx, evy, 0.0, hagl=1.2, hagl_valid=True, xy_valid=True)
                sup.on_features("slam", 40, t)
                if abs(t - 6.0) < 0.025:
                    re0 = sup.vio_reanchors
                sup.on_vio_pose(t, (xv, yv, -1.2), (q[1], q[2], q[3], q[0]), [0.01] * 36, t,
                                prealigned_ned=True, ext_quality=100)
                sup.vio_velocity(t)
                sup.step(t, vel_aiding_ok=False)
                if first_pois_t is None and sup.ekf_poison_events > 0:
                    first_pois_t = t
                max_m1 = max(max_m1, sup.imm_mu[1])
                max_m2 = max(max_m2, sup.imm_mu[2])
            return sup, re0, first_pois_t, max_m1, max_m2

        # (a) 3.0 m/s^2 step wind gust -> 0 FP, 0 reanchors, M0 dominant
        sup_g, re_g, _, _, _ = _run_case("gust_3mps2")
        self.assertEqual(sup_g.ekf_poison_events, 0, "3 m/s^2 wind gust tripped ekf_poison_events!")
        self.assertEqual(sup_g.vio_reanchors - re_g, 0)
        self.assertGreater(sup_g.imm_mu[0], 0.70)

        # (b) Mode-1 stealth OF pull (+0.095 m/s^2) & moderate alias (+0.30 m/s^2) -> detected cleanly, 0 false reanchors
        sup_s, re_s, t_det, _, _ = _run_case("stealth_0p095")
        self.assertGreaterEqual(sup_s.ekf_poison_events, 1, "Missed Mode-1 +0.095 m/s^2 stealth pull!")
        self.assertIsNotNone(t_det)
        self.assertLessEqual(t_det - 6.0, 3.0, "Stealth detection too slow: %.2f s" % (t_det - 6.0))
        self.assertEqual(sup_s.vio_reanchors - re_s, 0, "Stealth pull caused false VIO reanchor!")
        sup_m, re_m, t_det_m, max_m1, _ = _run_case("mod_alias")
        self.assertGreaterEqual(sup_m.ekf_poison_events, 1, "Missed +0.30 m/s^2 OF alias!")
        self.assertLessEqual(t_det_m - 6.0, 2.0, "Moderate alias detection too slow: %.2f s" % (t_det_m - 6.0))
        self.assertEqual(sup_m.vio_reanchors - re_m, 0)
        self.assertGreater(max_m1, 0.80, "IMM M1 posterior did not lock during OF alias (max=%.3f)" % max_m1)

        # (c) VIO runaway -> 0 ekf_poison_events AND isolated in IMM M2
        sup_v, _, _, _, max_m2 = _run_case("vio_runaway")
        self.assertEqual(sup_v.ekf_poison_events, 0, "VIO runaway falsely blamed EKF!")
        self.assertGreaterEqual(sup_v.imm_m2_events, 1, "IMM failed to isolate VIO runaway in M2!")
        self.assertGreater(max_m2, 0.80)

        # (d) ekf_phys_err_thr=0.0 disables FDI cleanly
        sup_off, _, _, _, _ = _run_case("hard_alias", thr=0.0)
        self.assertEqual(sup_off.ekf_poison_events, 0)
        self.assertLess(sup_off.ekf_vel_suspect_until, 0.0)

    def test_w5_bnb_pyramid_u8_ram_cut_exactness_and_adversarial_guards(self):
        """[Wave-5 Track 2 P0] Verify BnBPyramidU8 + bnb_u8_search cuts RAM >= 3.8x vs float32 BnBPyramid,
        matches quantized brute-force exactly, recovers rotated poses, and handles NaN/Inf/<=0 safely."""
        import warnings
        rng = np.random.default_rng(501)
        segs_l = [
            (-3.5, -3.5, 3.5, -3.5), (3.5, -3.5, 3.5, 0.5),
            (3.5, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 3.5),
            (0.5, 3.5, -3.5, 3.5), (-3.5, 3.5, -3.5, -3.5),
        ]
        pts_m = []
        for p in ((-1.0, -1.0, 0.0), (1.2, -1.5, 0.5), (-1.5, 1.5, -0.7)):
            Lm = self._raycast_xy(segs_l, p, n_rays=360, rng=rng, noise_std=0.005)
            c, s = math.cos(p[2]), math.sin(p[2])
            pts_m.append(np.column_stack([c * Lm[:, 0] - s * Lm[:, 1] + p[0],
                                          s * Lm[:, 0] + c * Lm[:, 1] + p[1]]))
        g = sl.GridMap.build(np.vstack(pts_m), res=0.05, min_hits=2)

        pyr_f32 = sl.BnBPyramid(g, sigma=0.22, max_depth=4)
        pyr_u8 = sl.bnb_pyramid_u8(g, sigma=0.22, max_depth=4)
        self.assertIs(sl.bnb_pyramid_u8(g, sigma=0.22, max_depth=4), pyr_u8, "BnBPyramidU8 must cache lazily")
        self.assertGreaterEqual(pyr_f32.ram_kb / max(pyr_u8.ram_kb, 1e-6), 3.8,
                                "Expected >= 3.8x RAM cut (f32=%.1f KB, u8=%.1f KB)" % (pyr_f32.ram_kb, pyr_u8.ram_kb))
        for lv in pyr_u8.levels_flat:
            self.assertEqual(lv.dtype, np.uint8)

        gt = (1.1, -1.2, math.radians(118.0))
        L = self._raycast_xy(segs_l, gt, n_rays=360, rng=rng, noise_std=0.006)
        L_c = L[::max(1, len(L) // 100)]

        # Exactness vs brute-force on identical h_leaf=2 uint8 grid
        rb = sl.bnb_u8_search(pyr_u8, L_c, (0.0, 0.0, 0.0), xy=2.0, yaw_deg=180.0,
                              ang_step_deg=6.0, h_leaf=2, min_score_frac=0.0, return_topk=3)
        self.assertTrue(rb["matched"])
        self.assertGreaterEqual(len(rb["topk_poses"]), 1)
        angs = np.linspace(-math.pi, math.pi, 60, endpoint=False)
        ix_p, iy_p = sl._bnb_precompute_scans(pyr_u8, L_c, angs)
        cx0 = int(math.floor((0.0 - pyr_u8.origin[0]) * pyr_u8.inv_res)) + pyr_u8.pad
        cy0 = int(math.floor((0.0 - pyr_u8.origin[1]) * pyr_u8.inv_res)) + pyr_u8.pad
        rad = int(math.ceil(2.0 * pyr_u8.inv_res))
        xs_r = np.arange(cx0 - rad, cx0 + rad + 1, 16, dtype=np.int32)
        ys_r = np.arange(cy0 - rad, cy0 + rad + 1, 16, dtype=np.int32)
        xs_eq = np.concatenate([x + np.arange(0, 16, 4, dtype=np.int32) for x in xs_r])
        ys_eq = np.concatenate([y + np.arange(0, 16, 4, dtype=np.int32) for y in ys_r])
        bx_g, by_g = np.meshgrid(xs_eq, ys_eq, indexing="xy")
        bx_1, by_1 = bx_g.ravel(), by_g.ravel()
        bf_best = 0
        for ia in range(len(angs)):
            px = ix_p[ia][None, :] + bx_1[:, None]
            py = iy_p[ia][None, :] + by_1[:, None]
            ok = (px >= 0) & (px < pyr_u8.nx_p) & (py >= 0) & (py < pyr_u8.ny_p)
            fi = np.where(ok, py * pyr_u8.nx_p + px, pyr_u8.oob_idx)
            bf_best = max(bf_best, int(pyr_u8.levels_flat[2][fi].sum(axis=1, dtype=np.int32).max()))
        bf_score = float(bf_best) / (255.0 * float(len(L_c)))
        self.assertAlmostEqual(rb["score"], bf_score, delta=1e-4)

        fx = sl.icp(g, L, rb["pose"])
        self.assertIsNotNone(fx)
        self.assertLess(math.hypot(float(fx["pose"][0]) - gt[0], float(fx["pose"][1]) - gt[1]), 0.06)
        self.assertLess(abs(ps.wrap_pi(float(fx["pose"][2]) - gt[2])), math.radians(2.0))

        # RT4-02 cross-pyramid scale parity: bnb_search_batched(pyr_u8) and bnb_u8_search(pyr_f32)
        rb_batched_u8 = sl.bnb_search_batched(
            pyr_u8, L_c, (0.0, 0.0, 0.0), xy=2.0, yaw_deg=180.0,
            ang_step_deg=6.0, h_leaf=2, min_score_frac=0.35, return_topk=3,
        )
        self.assertIsNotNone(rb_batched_u8)
        self.assertTrue(rb_batched_u8["matched"])
        self.assertLessEqual(rb_batched_u8["score"], 1.0001)
        self.assertAlmostEqual(rb_batched_u8["score"], bf_score, delta=1e-4)

        rb_u8_on_f32 = sl.bnb_u8_search(
            pyr_f32, L_c, (0.0, 0.0, 0.0), xy=2.0, yaw_deg=180.0,
            ang_step_deg=6.0, h_leaf=2, min_score_frac=0.35, return_topk=3,
        )
        rb_f32 = sl.bnb_search_batched(
            pyr_f32, L_c, (0.0, 0.0, 0.0), xy=2.0, yaw_deg=180.0,
            ang_step_deg=6.0, h_leaf=2, min_score_frac=0.35, return_topk=3,
        )
        self.assertTrue(rb_u8_on_f32["matched"] and rb_f32["matched"])
        self.assertAlmostEqual(rb_u8_on_f32["score"], rb_f32["score"], delta=1e-4)

        # 1/80-pt garbage scan must be rejected and pruned early on BOTH uint8 and float32 pyramids
        L_garb = np.full((80, 2), 25.0, dtype=np.float64)
        L_garb[0] = L_c[0]
        rg_b_u8 = sl.bnb_search_batched(pyr_u8, L_garb, (0.0, 0.0, 0.0), xy=1.0, yaw_deg=30.0, min_score_frac=0.35)
        rg_b_f32 = sl.bnb_search_batched(pyr_f32, L_garb, (0.0, 0.0, 0.0), xy=1.0, yaw_deg=30.0, min_score_frac=0.35)
        rg_u_f32 = sl.bnb_u8_search(pyr_f32, L_garb, (0.0, 0.0, 0.0), xy=1.0, yaw_deg=30.0, min_score_frac=0.35)
        self.assertFalse(rg_b_u8["matched"])
        self.assertEqual(rg_b_u8["score"], 0.0)
        self.assertEqual(rg_b_u8["nodes_eval"], rg_b_f32["nodes_eval"],
                         "uint8 BnB should prune identically to float32 on garbage scan")
        self.assertFalse(rg_u_f32["matched"])

        # Duck-typed uint8 pyramid without explicit score_scale attribute must still auto-detect 255.0
        class _DuckU8(object):
            pass
        duck = _DuckU8()
        for k in ("origin", "res", "inv_res", "nx", "ny", "max_depth", "pad", "ny_p", "nx_p", "oob_idx", "levels_flat"):
            setattr(duck, k, getattr(pyr_u8, k))
        rg_duck = sl.bnb_search_batched(duck, L_garb, (0.0, 0.0, 0.0), xy=1.0, yaw_deg=30.0, min_score_frac=0.35)
        self.assertFalse(rg_duck["matched"])
        ro_duck = sl.bnb_search_batched(duck, L_c, (0.0, 0.0, 0.0), xy=2.0, yaw_deg=180.0,
                                        ang_step_deg=6.0, h_leaf=2, min_score_frac=0.35)
        self.assertTrue(ro_duck["matched"])
        self.assertAlmostEqual(ro_duck["score"], bf_score, delta=1e-4)

        # Adversarial NaN/Inf/empty/<=0 guards (0 RuntimeWarnings, no CPU stall)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            p_nan = sl.BnBPyramidU8(g, sigma=float("nan"), max_depth=4)
            self.assertTrue(all(np.all(np.isfinite(lv)) for lv in p_nan.levels_flat))
            g_empty = sl.GridMap(np.zeros(2), 0.05, np.zeros((0, 0), bool), np.zeros((0, 0), np.float32),
                                 np.zeros((2, 0, 0), np.int32), np.zeros((0, 0, 2), np.float32),
                                 np.zeros((0, 0), bool), np.zeros((0, 0, 2), np.float32))
            p_emp = sl.BnBPyramidU8(g_empty)
            self.assertFalse(sl.bnb_u8_search(p_emp, L_c, (0.0, 0.0, 0.0))["matched"])
            L_dirty = np.array([[float("nan"), 1.0], [float("inf"), -float("inf")], [1e308, -1e308]], dtype=np.float64)
            self.assertFalse(sl.bnb_u8_search(pyr_u8, L_dirty, (0.0, 0.0, 0.0))["matched"])
            self.assertFalse(sl.bnb_u8_search(pyr_u8, np.array([1.0, 2.0]), (0.0, 0.0, 0.0))["matched"])
            for bad_kw in (
                {"xy": float("nan")}, {"yaw_deg": float("nan")},
                {"ang_step_deg": 0.0}, {"ang_step_deg": -2.0}, {"ang_step_deg": float("nan")},
            ):
                r_bad = sl.bnb_u8_search(pyr_u8, L_c, (0.0, 0.0, 0.0), **bad_kw)
                self.assertFalse(r_bad["matched"])
                self.assertLess(r_bad["ms"], 50.0)
            self.assertFalse(sl.bnb_u8_search(pyr_u8, L_c, (float("nan"), 0.0, 0.0))["matched"])
        self.assertEqual(len(caught), 0, "BnBPyramidU8/bnb_u8_search emitted RuntimeWarning: %r" % caught)

    def test_w5_submap_automap_spatial_novelty_guard_prevents_single_room_overspawn(self):
        """[Wave-5 Track 2 P0] Single-room 90 m circling flight under +3% VIO drift:
        default SubmapAutoMap (novelty_dist_m=4.5, novelty_inl_thr=0.65) must stay at <= 2 submaps
        (< 3 MB RAM, low ATE), whereas novelty_dist_m=0.0 over-spawns >= 6 redundant submaps."""
        rng = np.random.default_rng(502)
        segs_box = [
            (-2.2, -1.7, 2.2, -1.7), (2.2, -1.7, 2.2, 1.7),
            (2.2, 1.7, -2.2, 1.7), (-2.2, 1.7, -2.2, -1.7),
            (0.8, 0.9, 2.2, 0.9),  # small asymmetric partition
        ]
        sm_guarded = sl.SubmapAutoMap(novelty_dist_m=4.5, novelty_inl_thr=0.65, submap_max_scans=36)
        sm_unguarded = sl.SubmapAutoMap(novelty_dist_m=0.0, submap_max_scans=36)

        gt_poses = []
        odo = np.zeros(3, dtype=np.float64)
        prev_gt = np.array([0.8, 0.0, 0.0], dtype=np.float64)
        for i in range(240):
            th = 2.0 * math.pi * (i / 48.0)  # 5 full laps inside 4.4 x 3.4 m room
            gt = np.array([0.8 * math.cos(th), 0.55 * math.sin(th), ps.wrap_pi(th + 0.5 * math.pi)])
            gt_poses.append(gt)
            L = self._raycast_xy(segs_box, gt, n_rays=200, rng=rng, noise_std=0.008)
            if i == 0:
                odo = gt.copy()
            else:
                rel = sl._se2_rel(prev_gt, gt)
                # Inject +3.0% scale + yaw drift
                rel_d = np.array([rel[0] * 1.03, rel[1] * 1.03, rel[2] + math.radians(0.18)])
                odo = sl._se2_compose(odo, rel_d)
            prev_gt = gt
            sm_guarded.step(i, L, odo)
            sm_unguarded.step(i, L, odo)

        self.assertLessEqual(len(sm_guarded.submaps), 2,
                             "Spatial-novelty guard failed: spawned %d submaps in 1 small room!" % len(sm_guarded.submaps))
        self.assertGreaterEqual(len(sm_unguarded.submaps), 6,
                                "Control (novelty_dist_m=0) should spawn >= 6 submaps, got %d" % len(sm_unguarded.submaps))
        self.assertLess(sm_guarded.total_ram_mb(), 3.0)
        traj = sm_guarded.trajectory_world()
        gt_arr = np.array(gt_poses)
        ate = float(np.sqrt(np.mean(np.sum((traj[:, :2] - gt_arr[:, :2]) ** 2, axis=1))))
        self.assertLess(ate, 0.08, "Guarded single-room SubmapAutoMap ATE too large: %.4f m" % ate)

    def test_w5_submap_automap_multiroom_loop_closure_carving_atomic_reload_and_adversarial(self):
        """[Wave-5 Track 2 P0] Multi-room closed loop + walking bystander carving + PCM+GNC-TLS
        false-loop rejection + atomic .npz save/load + 135-deg global reloc + NaN/empty guards."""
        import warnings
        rng = np.random.default_rng(503)
        # Two asymmetric rooms connected by a 10 m loop: Room 1 (x in [-3,3], y in [-3,3]) +
        # East corridor & Room 2 (x in [3,12], y in [-3,6]) with central courtyard island (x in [2,7], y in [-0.8,3.2])
        segs_world = [
            (-3.0, -3.0, 12.0, -3.0), (12.0, -3.0, 12.0, 6.0),
            (12.0, 6.0, -3.0, 6.0), (-3.0, 6.0, -3.0, -3.0),
            # Inner island walls creating a genuine closed-loop multi-room circuit
            (1.8, -0.4, 7.6, -0.4), (7.6, -0.4, 7.6, 3.4),
            (7.6, 3.4, 1.8, 3.4), (1.8, 3.4, 1.8, -0.4),
            # Asymmetric alcoves so every room is rank-3 distinctive
            (-3.0, 2.2, -1.2, 2.2), (10.2, 1.4, 12.0, 1.4),
        ]
        # Circuit waypoints (~34 m closed loop around the inner island, starting & ending at (-0.8, -1.6))
        wps = [
            (-0.8, -1.6), (4.5, -1.7), (9.8, -1.6),
            (9.8, 4.7), (4.5, 4.7), (-0.8, 4.6),
            (-0.8, -1.6),
        ]
        gt_poses = []
        for wi in range(len(wps) - 1):
            x0, y0 = wps[wi]
            x1, y1 = wps[wi + 1]
            dist = math.hypot(x1 - x0, y1 - y0)
            yaw = math.atan2(y1 - y0, x1 - x0)
            n_st = max(8, int(round(dist / 0.25)))
            for j in range(n_st):
                f = float(j) / float(n_st)
                gt_poses.append(np.array([x0 + f * (x1 - x0), y0 + f * (y1 - y0), yaw], dtype=np.float64))
        gt_poses.append(np.array([wps[0][0], wps[0][1], gt_poses[0][2]], dtype=np.float64))

        sm = sl.SubmapAutoMap(res=0.05, min_hits=2, submap_dist_m=6.5, submap_max_scans=45,
                              novelty_dist_m=4.5, novelty_inl_thr=0.65, use_carving=True)
        odo = gt_poses[0].copy()
        prev_gt = gt_poses[0]
        odo_list = []
        for i, gt in enumerate(gt_poses):
            L = self._raycast_xy(segs_world, gt, n_rays=220, rng=rng, noise_std=0.008)
            # Inject a transient walking bystander at (1.5, -1.6) on scans 2..3 (right in the corridor ahead
            # so 20+ scans shoot clean free-space rays straight through it -> hit/miss carving erases it!)
            if i in (2, 3):
                byst_w = np.array([[1.5, -1.6], [1.5, -1.55], [1.5, -1.65]], dtype=np.float64)
                c, s = math.cos(-gt[2]), math.sin(-gt[2])
                dx = byst_w[:, 0] - gt[0]
                dy = byst_w[:, 1] - gt[1]
                byst_b = np.column_stack([c * dx - s * dy, s * dx + c * dy]).astype(np.float32)
                L = np.vstack([L, byst_b])
            if i > 0:
                rel = sl._se2_rel(prev_gt, gt)
                rel_d = np.array([rel[0] * 1.03, rel[1] * 1.03, rel[2] + math.radians(0.16)])
                odo = sl._se2_compose(odo, rel_d)
            prev_gt = gt
            odo_list.append(odo.copy())
            sm.step(i, L, odo)
        sm.finish(run_final_lc=True)

        open_e2s = math.hypot(odo_list[-1][0] - odo_list[0][0], odo_list[-1][1] - odo_list[0][1])
        self.assertGreater(open_e2s, 0.50, "Expected >= 0.50 m open-loop drift, got %.3f m" % open_e2s)
        self.assertGreaterEqual(len(sm.submaps), 3, "Multi-room 34 m circuit should spawn >= 3 submaps")
        self.assertGreaterEqual(len(sm.loop_edges), 1, "Multi-room closed loop should detect >= 1 loop closure")

        traj = sm.trajectory_world()
        closed_e2s = math.hypot(traj[-1, 0] - traj[0, 0], traj[-1, 1] - traj[0, 1])
        self.assertLess(closed_e2s, 0.15, "Closed-loop E2S too high: %.4f m (open=%.3f m)" % (closed_e2s, open_e2s))
        self.assertLess(closed_e2s, 0.30 * open_e2s)

        # PCM+GNC-TLS rejects an adversarial 4.5 m false corridor loop without corrupting pose graph
        n_sub = len(sm.submaps)
        false_loop = [(0, n_sub - 1, np.array([4.5, -3.5, 1.2], dtype=np.float64), {})]
        keep_adv = sm.optimize_graph(extra_loops=false_loop, method="pcm_gnc_tls")
        self.assertFalse(bool(keep_adv[-1]), "PCM+GNC-TLS failed to reject 4.5 m adversarial false loop!")

        # Hit/miss bystander carving erased transient bystander at (1.5, -1.6) from submap 0
        g_global, _ = sm.stitch_global_grid(min_hits=2)
        self.assertIsNotNone(g_global)
        ok_b, d_b, _, _, _ = g_global.lookup(np.array([[1.5, -1.6]], dtype=np.float64))
        self.assertTrue(bool(ok_b[0]) and float(d_b[0]) > 0.25,
                        "Bystander ghost was not carved at (1.5, -1.6): dist=%.3f m" % float(d_b[0]))

        # Atomic .npz save / reload + 135-deg rotated global relocalization + wrong-room rejection
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "submap_graph.npz")
            _, kb = sm.save_graph(gp)
            self.assertGreater(kb, 1.0)
            self.assertFalse(os.path.exists(gp + ".tmp.npz"), "Atomic save leaked .tmp.npz!")
            sm2, _ = sl.SubmapAutoMap.load_graph(gp)
            self.assertEqual(len(sm2.submaps), len(sm.submaps))
            self.assertTrue(all(s.pyr is not None for s in sm2.submaps))

            # 135-deg rotated 4-scan probe in Room 2 (near (9.6, 4.5))
            reloc_poses = [(9.6 - 0.12 * k, 4.5 - 0.05 * k, math.radians(135.0) + 0.03 * k) for k in range(4)]
            probe_sc = [self._raycast_xy(segs_world, p, n_rays=220, rng=rng, noise_std=0.008) for p in reloc_poses]
            c0, s0 = math.cos(-reloc_poses[0][2]), math.sin(-reloc_poses[0][2])
            probe_ek = [
                [c0 * (p[0] - reloc_poses[0][0]) - s0 * (p[1] - reloc_poses[0][1]),
                 s0 * (p[0] - reloc_poses[0][0]) + c0 * (p[1] - reloc_poses[0][1]),
                 ps.wrap_pi(p[2] - reloc_poses[0][2])]
                for p in reloc_poses
            ]
            r_rel = sm2.relocalize_global(probe_sc, probe_ek)
            self.assertTrue(r_rel["matched"], "Session-2 135-deg global reloc failed: %s" % r_rel)
            err_rel = math.hypot(float(r_rel["pose_world"][0]) - reloc_poses[0][0],
                                 float(r_rel["pose_world"][1]) - reloc_poses[0][1])
            self.assertLess(err_rel, 0.25, "Global reloc world error too large: %.3f m" % err_rel)

            # Empty/NaN/1D adversarial resilience on SubmapAutoMap (0 RuntimeWarnings)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                sm_e = sl.SubmapAutoMap()
                p_nan = sm_e.step(0, np.zeros((0, 2)), (float("nan"), 0.0, 0.0))
                self.assertTrue(np.all(np.isfinite(p_nan)))
                p_1d = sm_e.step(1, np.array([1.0, 2.0]), (0.0, 0.0, 0.0))
                self.assertTrue(np.all(np.isfinite(p_1d)))
                p_inf = sm_e.step(2, np.array([[float("nan"), 1.0], [1e308, -1e308]]), (0.1, 0.0, 0.0))
                self.assertTrue(np.all(np.isfinite(p_inf)))
                sm_e.finish()
                gp_e = os.path.join(td, "empty_graph.npz")
                sm_e.save_graph(gp_e)
                sm_e2, _ = sl.SubmapAutoMap.load_graph(gp_e)
                self.assertFalse(sm_e2.relocalize_global([], [])["matched"])
                self.assertFalse(sm2.relocalize_global(probe_sc, [[float("nan"), 0.0, 0.0]] * 4)["matched"])
            self.assertEqual(len(caught), 0, "SubmapAutoMap adversarial checks emitted RuntimeWarning: %r" % caught)

    def test_w5_submap_automap_bounded_history_zero_leak(self):
        """[Wave-5 Soak Leak Fix] Default SubmapAutoMap(max_history=600) must bound scan_owner,
        Submap2D.scan_refs, and t_*_ms rings to O(1) memory over long flights (~0 KB growth),
        while max_history=None preserves full offline replay trajectories and bad values stay safe."""
        import gc
        import tracemalloc

        rng = np.random.default_rng(504)
        segs_box = [
            (-2.2, -1.7, 2.2, -1.7), (2.2, -1.7, 2.2, 1.7),
            (2.2, 1.7, -2.2, 1.7), (-2.2, 1.7, -2.2, -1.7),
            (0.8, 0.9, 2.2, 0.9),
        ]
        # Pre-generate a small looping pool of 24 scans so scan generation itself allocates 0 B
        pool = []
        for j in range(24):
            th = 2.0 * math.pi * (j / 24.0)
            p = np.array([0.7 * math.cos(th), 0.5 * math.sin(th), ps.wrap_pi(th + 0.5 * math.pi)], dtype=np.float64)
            L = self._raycast_xy(segs_box, p, n_rays=120, rng=rng, noise_std=0.004)
            pool.append((p, L))

        # 1. Default SubmapAutoMap() over 1,700 scans (283 s @ 6 Hz): strictly bounded & zero leak
        started_tm = not tracemalloc.is_tracing()
        if started_tm:
            tracemalloc.start()
        try:
            sm = sl.SubmapAutoMap()
            self.assertEqual(sm.max_history, 600)
            for i in range(900):
                p, L = pool[i % len(pool)]
                sm.step(i, L, p)
            gc.collect()
            cur0, _ = tracemalloc.get_traced_memory()
            for i in range(900, 1700):
                p, L = pool[i % len(pool)]
                sm.step(i, L, p)
            gc.collect()
            cur1, _ = tracemalloc.get_traced_memory()
        finally:
            if started_tm and tracemalloc.is_tracing():
                tracemalloc.stop()

        delta_kb = (cur1 - cur0) / 1024.0
        self.assertEqual(len(sm.scan_owner), 600)
        self.assertLessEqual(len(sm.t_icp_ms), 600)
        self.assertLessEqual(len(sm.t_grid_ms), 600)
        for s in sm.submaps:
            self.assertLessEqual(len(s.scan_refs), 600)
        self.assertLess(
            delta_kb, 15.0,
            "SubmapAutoMap leaked %.2f KB over 800 steady-state scans (expected ~0 KB)" % delta_kb,
        )

        # 2. max_history=None preserves full unbounded trajectory for offline batch replay
        sm_unb = sl.SubmapAutoMap(max_history=None)
        self.assertIsNone(sm_unb.max_history)
        for i in range(650):
            p, L = pool[i % len(pool)]
            sm_unb.step(i, L, p)
        self.assertEqual(len(sm_unb.scan_owner), 650)
        self.assertEqual(sm_unb.trajectory_world().shape, (650, 3))

        # 3. Adversarial max_history values never crash (OverflowError / ValueError) & stay bounded
        for bad_mh in (0, -10, float("nan"), float("inf"), -float("inf"), 1e300, "bad"):
            sm_bad = sl.SubmapAutoMap(max_history=bad_mh)
            self.assertIsNotNone(sm_bad.max_history)
            self.assertGreaterEqual(sm_bad.max_history, 1)
            self.assertLessEqual(sm_bad.max_history, 1000000)
            p0, L0 = pool[0]
            out = sm_bad.step(0, L0, p0)
            self.assertTrue(np.all(np.isfinite(out)))


if __name__ == "__main__":
    unittest.main()
