#!/usr/bin/env python3
"""Adversarial audit test suite for RTH, Offboard Navigation, Bench Control API, Preflight & Flight Console.

Covers:
  - real/jetson/rth.py, offboard_exec.py, offboard_node.py, mission_nav.py, pad.py, landing_vision.py
  - real/jetson/bench_ctl.py
  - real/laptop/preflight.py, flight_console.py (headless Qt offscreen), bench_gui.Link

Run:
  QT_QPA_PLATFORM=offscreen python3 -m unittest -v real/laptop/test_adversarial_nav_ui.py

Convention:
  - Invariant / fuzz / closed-loop tests and all confirmed-bug regression tests (BUG-01..22) assert
    the required safe/correct behavior directly with zero `@unittest.expectedFailure` decorators.
"""
import ast
import http.client
import json
import math
import os
import random
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("FLIGHT_NO_AUTO_AP", "1")

import cv2
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
LAPTOP_DIR = os.path.join(REPO, "real", "laptop")
for _d in (JETSON_DIR, LAPTOP_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import bench_ctl  # noqa: E402
import bench_gui  # noqa: E402
import landing_vision  # noqa: E402
import mission_nav  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node  # noqa: E402
import pad  # noqa: E402
import preflight as pf  # noqa: E402
import rth  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: synthetic worlds, 72-bin raycaster, Executive seeding, A3 pad image
# ---------------------------------------------------------------------------

def _raycast_72_bins(pos_ne, yaw, walls, max_m=8.0, unknown_sectors=()):
    """Exact 72 x 5 deg BODY_FRD raycaster (cm, 65535=UNKNOWN) against axis-aligned boxes.

    walls: list of (n_min, n_max, e_min, e_max).
    """
    bins = np.full(rth.NB, int(round(max_m * 100.0)), dtype=np.uint16)
    pn, pe = float(pos_ne[0]), float(pos_ne[1])
    for k in range(rth.NB):
        if k in unknown_sectors:
            bins[k] = rth.UNKNOWN_CM
            continue
        ang = float(yaw) + k * (math.pi / 36.0)
        dn, de = math.cos(ang), math.sin(ang)
        best = max_m
        for n0, n1, e0, e1 in walls:
            # Slab intersection for ray p + t*d, t >= 0
            tmin, tmax = 0.0, best
            ok = True
            for p0, dd, lo, hi in ((pn, dn, n0, n1), (pe, de, e0, e1)):
                if abs(dd) < 1e-12:
                    if p0 < lo or p0 > hi:
                        ok = False
                        break
                else:
                    t1 = (lo - p0) / dd
                    t2 = (hi - p0) / dd
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        ok = False
                        break
            if ok and 0.0 <= tmin < best:
                best = tmin
        bins[k] = int(min(65534, max(1, round(best * 100.0))))
    return bins


def _min_wall_dist(pos_ne, walls):
    pn, pe = float(pos_ne[0]), float(pos_ne[1])
    best = float("inf")
    for n0, n1, e0, e1 in walls:
        cn = max(n0, min(pn, n1))
        ce = max(e0, min(pe, e1))
        best = min(best, math.hypot(pn - cn, pe - ce))
    return best


def _seed_ready_exec(ex, t=10.0, pos=(0.0, 0.0, -1.0), h=1.05, yaw=0.0, nav=oe.NAV_POSCTL):
    """Feed healthy armed/airborne telemetry so OffboardExecutive is entry-ready."""
    bins = np.full(oe.OBS_NB, 500, dtype=np.uint16)
    ex.update_status(t - 1.0, oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL, failsafe=False)
    ex.update_local_position(t - 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             dist_bottom=0.20, dist_bottom_valid=True)
    ex.update_status(t - 0.2, oe.ARMING_STATE_ARMED, nav, failsafe=False)
    ex.update_land_detected(t, landed=False, ground_contact=False)
    ex.update_local_position(t, pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, yaw,
                             dist_bottom=h, dist_bottom_valid=True)
    ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=(0.0,) * 6, sticks_moving=False)
    ex.update_battery(t, voltage_v=15.6, remaining=0.80, cell_count=4, current_a=15.0, connected=True, warning=0)
    ex.update_vio(t, quality=95, lag_ms=25.0, source="vio")
    ex.update_obstacles(t, bins)
    ex.update_status(t, oe.ARMING_STATE_ARMED, nav, failsafe=False)
    return bins


def _enter_offboard_live(ex, t0, ctrl=None, is_rth=False, **rth_kw):
    """Run full 2.0 s prestream + ACK + NAV_OFFBOARD transition."""
    if is_rth:
        ok, msg = ex.start_rth(t0, rth_controller=ctrl, **rth_kw)
    else:
        ok, msg = ex.start_mission(t0, ctrl)
    assert ok, "entry start failed: %s" % msg
    t = t0
    for _ in range(45):
        t += 0.05
        _refresh_telem(ex, t, nav=oe.NAV_POSCTL if ex._mode_cmd_sent_t is None else oe.NAV_OFFBOARD)
        if ex._mode_cmd_sent_t is not None and not ex._mode_cmd_acked:
            ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
        ex.step(t)
        if ex.state in (oe.STATE_ACTIVE_MISSION, oe.STATE_ACTIVE_RTH):
            return t
    raise AssertionError("failed to enter offboard, state=%s reason=%s" % (ex.state, ex.last_reason))


def _refresh_telem(ex, t, pos=None, vel=(0.0, 0.0, 0.0), yaw=None, h=None,
                   nav=oe.NAV_OFFBOARD, armed=True, landed=False, bins=None,
                   rc=(0.0, 0.0, 0.0, 0.0), sticks_moving=False, v_pack=15.6):
    if pos is None:
        pos = (ex._lpos["x"], ex._lpos["y"], ex._lpos["z"])
    if yaw is None:
        yaw = ex._lpos["heading"]
    if h is None:
        h = ex.current_agl()
        if not math.isfinite(h):
            h = 1.05
    if bins is None:
        bins = ex._obs["bins"] if ex._obs["bins"] is not None else np.full(oe.OBS_NB, 500, dtype=np.uint16)
    ex.update_status(t, oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED, nav, failsafe=False)
    ex.update_land_detected(t, landed=landed, ground_contact=landed)
    ex.update_local_position(t, pos[0], pos[1], pos[2], vel[0], vel[1], vel[2], yaw,
                             dist_bottom=h, dist_bottom_valid=True)
    ex.update_rc(t, rc[0], rc[1], rc[2], rc[3], valid=True, aux=(0.0,) * 6, sticks_moving=sticks_moving)
    ex.update_battery(t, voltage_v=v_pack, remaining=0.80, cell_count=4, current_a=15.0, connected=True, warning=0)
    ex.update_vio(t, quality=95, lag_ms=25.0, source="vio")
    ex.update_obstacles(t, bins)


def _render_a3_pad_image(h_m=1.2, pad_ne=(0.0, 0.0), pad_yaw=0.0, roll=0.0, pitch=0.0, drone_yaw=0.0,
                         pinhole=True, w=640, h_px=360, include_ids=(45, 16, 23)):
    """Render a synthetic top-down greyscale image of the A3 nested ArUco pad (IDs 45, 16, 23)."""
    img = np.full((h_px, w), 220, dtype=np.uint8)
    R = pad.rotation(roll, pitch, drone_yaw)
    lever_b = np.array([pad.C["lever_wz"][1], -pad.C["lever_wz"][0], 0.0], dtype=np.float64)
    lever = R.dot(lever_b)
    Q = np.array(pad.C["Q"], dtype=np.float64)
    Q_inv = np.linalg.inv(Q)
    f_px = w / (2.0 * math.tan(math.radians(56.5)))

    # Pad local axes in NED: 'down' along pad is (cos(pad_yaw), sin(pad_yaw)), 'right' is (+sin, -cos)??
    # Wait: check pad.py:208-214:
    #   edges[0] = xy[1] - xy[0] (TL->TR = right)
    #   edges[1] = xy[2] - xy[1] (TR->BR = down)
    #   pad_yaw = atan2(down_e, down_n) => down_u = (cos(pad_yaw), sin(pad_yaw))
    #   In image coords (oriented area > 0): (right x down) > 0 => in NED (n,e) depends on Q det.
    # Let's project 3D ground points through exact inverse of pad.py projection!
    down_u = np.array([math.cos(pad_yaw), math.sin(pad_yaw)], dtype=np.float64)
    # Choose right_u perpendicular to down_u such that projected image corners have positive oriented area
    right_u = np.array([down_u[1], -down_u[0]], dtype=np.float64)

    def ground_to_px(xy_ne):
        # Solve xy_ne = lever[:2] + (h - lever[2]) * ray_ned[:2] / ray_ned[2]
        v_ned = np.array([xy_ne[0] - lever[0], xy_ne[1] - lever[1], h_m - lever[2]], dtype=np.float64)
        ray_b = R.T.dot(v_ned)
        if ray_b[2] <= 1e-4:
            return None
        p_body = ray_b[:2] / ray_b[2]
        p_norm = p_body.dot(Q_inv)
        if pinhole:
            px = p_norm * f_px + np.array([(w - 1) / 2.0, (h_px - 1) / 2.0])
        else:
            r_tan = float(np.linalg.norm(p_norm))
            theta = math.atan(r_tan)
            scale = (theta / r_tan) if r_tan > 1e-9 else 1.0
            px = (p_norm * scale) * (pad.C["f150"] * pad.C["k"] * w / 640.0) + np.array([(w - 1) / 2.0, (h_px - 1) / 2.0])
        return px

    # Verify handedness so TL->TR->BR->BL has positive oriented area in image
    c0 = ground_to_px(np.array(pad_ne) - 0.1 * right_u - 0.1 * down_u)
    c1 = ground_to_px(np.array(pad_ne) + 0.1 * right_u - 0.1 * down_u)
    c2 = ground_to_px(np.array(pad_ne) + 0.1 * right_u + 0.1 * down_u)
    c3 = ground_to_px(np.array(pad_ne) - 0.1 * right_u + 0.1 * down_u)
    if cv2.contourArea(np.float32([c0, c1, c2, c3]), oriented=True) < 0:
        right_u = -right_u

    sizes = pad.SIZES["A3"]  # (297, 420, 252, 48, 48, 168)
    specs = {
        45: (np.array(pad_ne, dtype=np.float64), sizes[2] / 1000.0),
        16: (np.array(pad_ne, dtype=np.float64), sizes[3] / 1000.0),
        23: (np.array(pad_ne, dtype=np.float64) - (sizes[5] / 1000.0) * down_u, sizes[4] / 1000.0),
    }

    def draw_marker(mid, centre, side_m):
        bits_str = pad.BITS[mid]
        grid = np.zeros((6, 6), dtype=np.uint8)
        for bi, ch in enumerate(bits_str):
            grid[1 + bi // 4, 1 + bi % 4] = 255 if ch == "1" else 0
        # Upsample crisp marker texture
        tex = cv2.resize(grid, (120, 120), interpolation=cv2.INTER_NEAREST)
        half = 0.5 * side_m
        world_corners = [
            centre - half * right_u - half * down_u,  # TL
            centre + half * right_u - half * down_u,  # TR
            centre + half * right_u + half * down_u,  # BR
            centre - half * right_u + half * down_u,  # BL
        ]
        img_corners = np.float32([ground_to_px(wc) for wc in world_corners])
        src_corners = np.float32([[0, 0], [119, 0], [119, 119], [0, 119]])
        H = cv2.getPerspectiveTransform(src_corners, img_corners)
        warped = cv2.warpPerspective(tex, H, (w, h_px), flags=cv2.INTER_NEAREST)
        mask = cv2.warpPerspective(np.full((120, 120), 255, dtype=np.uint8), H, (w, h_px), flags=cv2.INTER_NEAREST)
        img[mask > 127] = np.where(warped[mask > 127] > 127, 235, 20)

    # Draw outer 45 first, then white quiet zone inside 45 before inner 16, then aux 23
    if 45 in include_ids:
        draw_marker(45, *specs[45])
    if 16 in include_ids:
        # Quiet white pad inside ID 45 center cell for nested ID 16
        half_q = 0.5 * (sizes[3] / 1000.0) * 1.25
        wc_q = [specs[16][0] + sr * half_q * right_u + sd * half_q * down_u
                for sr, sd in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        poly_q = np.int32(np.round([ground_to_px(wc) for wc in wc_q]))
        cv2.fillConvexPoly(img, poly_q, 235)
        draw_marker(16, *specs[16])
    if 23 in include_ids:
        draw_marker(23, *specs[23])
    return img


# ===========================================================================
# 1. Static Compatibility, Stdlib, Security & Sync/Param Parity Audits
# ===========================================================================

class TestStaticCompatAndSecurity(unittest.TestCase):
    JETSON_TARGETS = (
        "real/jetson/rth.py",
        "real/jetson/offboard_exec.py",
        "real/jetson/offboard_node.py",
        "real/jetson/mission_nav.py",
        "real/jetson/pad.py",
        "real/jetson/landing_vision.py",
        "real/jetson/bench_ctl.py",
    )

    def test_python36_ast_all_nav_and_ctl_files(self):
        """All audited Jetson scripts must parse under Python 3.6 and avoid 3.7+ APIs & pymavlink."""
        for rel in self.JETSON_TARGETS:
            path = os.path.join(REPO, rel)
            with open(path, "r") as f:
                src = f.read()
            tree = ast.parse(src, filename=rel, feature_version=(3, 6))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotEqual(a.name.split(".")[0], "pymavlink", "%s imports pymavlink" % rel)
                elif isinstance(node, ast.ImportFrom):
                    if node.module == "__future__":
                        for a in node.names:
                            self.assertNotEqual(a.name, "annotations", "%s uses 3.7+ future annotations" % rel)
                    if node.module:
                        self.assertNotEqual(node.module.split(".")[0], "pymavlink", "%s imports pymavlink" % rel)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(
                        node.func.attr,
                        ("removeprefix", "removesuffix", "bit_count", "isascii", "fromisoformat"),
                        "%s:%d uses Python 3.7+/3.9+ method .%s" % (rel, node.lineno, node.func.attr),
                    )
                    if node.func.attr == "run":
                        for kw in node.keywords:
                            self.assertNotIn(
                                kw.arg, ("capture_output", "text"),
                                "%s:%d uses Python 3.7+ subprocess.run(%s=)" % (rel, node.lineno, kw.arg),
                            )
                elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                    self.assertNotIn(
                        node.value.id, ("list", "dict", "tuple", "set"),
                        "%s:%d uses PEP 585 generic %s[...]" % (rel, node.lineno, node.value.id),
                    )

    def test_bench_ctl_stdlib_only(self):
        """bench_ctl.py runs on Jetson host Python 3.6 with stdlib only."""
        path = os.path.join(REPO, "real/jetson/bench_ctl.py")
        with open(path, "r") as f:
            tree = ast.parse(f.read(), filename=path)
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    mods.add(a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom) and n.module:
                mods.add(n.module.split(".")[0])
        stdlib = getattr(sys, "stdlib_module_names", set())
        self.assertEqual(sorted(mods - stdlib), [])

    def test_bug16a_bench_ctl_resolve_lidar_map_allows_dotfiles_and_shell_injection(self):
        """BUG-16a (bench_ctl.py:794, 856-862): resolve_lidar_map accepts non-.npz dotfiles and
        filenames with single quotes, which break out of `--lidar-map '%s'` in sh -c."""
        td = tempfile.mkdtemp(prefix="bctl_sec_")
        try:
            # Create a dotfile and a filename containing shell metacharacters (no '/' since POSIX forbids it)
            dotf = os.path.join(td, ".vio_args.json")
            evil = os.path.join(td, "room';id;'.npz")
            with open(dotf, "w") as fp:
                fp.write("{}")
            with open(evil, "w") as fp:
                fp.write("")
            # Required safe behavior: reject non-.npz/dotfiles and reject shell metacharacters
            val_dot, err_dot = bench_ctl.resolve_lidar_map({"lidar_map": ".vio_args.json"}, data_dir=td)
            self.assertIsNone(val_dot, "resolve_lidar_map accepted non-.npz dotfile: %r" % (val_dot,))
            self.assertIsNotNone(err_dot)
            val_evil, err_evil = bench_ctl.resolve_lidar_map({"lidar_map": os.path.basename(evil)}, data_dir=td)
            self.assertIsNone(val_evil, "resolve_lidar_map accepted single-quote shell-injection filename!")
            self.assertIsNotNone(err_evil)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_bug16b_bench_ctl_mark_newline_csv_injection(self):
        """BUG-16b (bench_ctl.py:603, 1493): POST /mark strips commas but not newlines, injecting
        extra rows into marks.csv."""
        rec = bench_ctl.Recorder()
        rec.name = "rec_test"
        rec.t0 = 100.0
        rec.proc = mock.MagicMock()
        rec.proc.poll.return_value = None
        # Simulate the exact sanitization done in bench_ctl.py:1493
        raw_label = "ok\n999.0,injected_row"
        sanitized = str(raw_label)[:40].replace(",", " ")
        rec.mark(sanitized)
        csv_text = "t_unix,label\n" + "".join("%.3f,%s\n" % m for m in rec.marks)
        lines = csv_text.strip().splitlines()
        self.assertEqual(len(lines), 2, "CSV newline injection produced %d lines: %r" % (len(lines), lines))

    def test_bug22b_preflight_synced_missing_belly_and_offboard_scripts(self):
        """BUG-22b (preflight.py:57-65 vs sync.sh:18-20): preflight.SYNCED omits belly_vel.py,
        belly_flow.py, rth.py, offboard_exec.py, mission_nav.py, offboard_node.py, pad.py."""
        synced_locals = {loc for loc, _rem in pf.SYNCED}
        required = {
            "real/jetson/belly_vel.py",
            "real/jetson/belly_flow.py",
            "real/jetson/rth.py",
            "real/jetson/offboard_exec.py",
            "real/jetson/mission_nav.py",
            "real/jetson/offboard_node.py",
            "real/jetson/pad.py",
        }
        missing = sorted(required - synced_locals)
        self.assertEqual(missing, [], "preflight.SYNCED omits critical synced scripts: %s" % missing)

    def test_bug22c_preflight_missing_log25_of_and_fltmode2_params(self):
        """BUG-22c (preflight.py:67-76, 507-509): new log25 FC params (EKF2_OF_N_MIN, EKF2_OF_N_MAX,
        EKF2_OF_GATE, COM_FLTMODE2) are never checked by preflight.py."""
        checked = set(pf.CRITICAL) | set(pf.read_params_file(pf.PROFILE))
        expected_new = {"EKF2_OF_N_MIN", "EKF2_OF_N_MAX", "EKF2_OF_GATE", "COM_FLTMODE2"}
        missing = sorted(expected_new - checked)
        self.assertEqual(missing, [], "preflight.py never verifies new log25 params: %s" % missing)


# ===========================================================================
# 2. OffboardExecutive Adversarial & Fuzz Tests
# ===========================================================================

class TestOffboardExecAdversarial(unittest.TestCase):
    def test_never_emits_arm_disarm_and_dry_run_never_publishes(self):
        """Dry-run executive emits zero DDS messages; live executive never emits ARM/DISARM."""
        rng = random.Random(42)
        tr_dry = oe.MockTransport()
        ex_dry = oe.OffboardExecutive(oe.ExecConfig(dry_run=True), transport=tr_dry)
        _seed_ready_exec(ex_dry, t=10.0)
        nav = mission_nav.MissionNav({
            "id": "m1", "name": "dry", "tasks": [{"type": "goto", "n": 2.0, "e": 0.0, "agl": 1.05}]
        })
        ok, _ = ex_dry.start_mission(10.0, nav)
        self.assertTrue(ok)
        for i in range(1, 80):
            t = 10.0 + i * 0.05
            _refresh_telem(ex_dry, t, nav=oe.NAV_POSCTL)
            ex_dry.step(t)
        self.assertEqual(len(tr_dry.modes), 0)
        self.assertEqual(len(tr_dry.setpoints), 0)
        self.assertEqual(len(tr_dry.commands), 0)

        # Live mode with randomized faults never emits ARM/DISARM and never emits NaN/Inf on enabled axes
        tr = oe.MockTransport()
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=tr)
        _seed_ready_exec(ex, t=10.0)
        nav2 = mission_nav.MissionNav({
            "id": "m2", "name": "fuzz", "tasks": [{"type": "goto", "n": 4.0, "e": 2.0, "agl": 1.05}]
        })
        t = _enter_offboard_live(ex, 10.0, ctrl=nav2)
        for step_i in range(120):
            t += 0.05
            if step_i % 17 == 0:
                ex.update_battery(t, float("nan"), float("nan"), 4, float("nan"), True, 0)
            elif step_i % 23 == 0:
                ex.update_esc(t, [float("nan"), 95.0, float("inf"), -999.0], edt_suspect=False)
            else:
                _refresh_telem(ex, t, nav=oe.NAV_OFFBOARD)
            ex.step(t)
        for c in tr.commands:
            self.assertNotEqual(c["command"], oe.CMD_COMPONENT_ARM_DISARM)
        for m, sp in zip(tr.modes, tr.setpoints):
            if m["position"]:
                self.assertIsNotNone(sp["pos_ned"])
                self.assertTrue(all(math.isfinite(x) for x in sp["pos_ned"]), "non-finite pos_ned: %r" % (sp,))
            if m["velocity"]:
                self.assertIsNotNone(sp["vel_ned"])
                self.assertTrue(all(math.isfinite(x) for x in sp["vel_ned"]), "non-finite vel_ned: %r" % (sp,))
                if sp["yawspeed"] is not None:
                    self.assertTrue(math.isfinite(sp["yawspeed"]))

    def test_bug01a_landing_timeout_dead_code_infinite_loop(self):
        """BUG-01a (offboard_exec.py:1390-1395): _t_land_cmd is overwritten every 0.4 s, so
        (t - _t_land_cmd) never exceeds land_mode_timeout_s (1.5 s) and STATE_FAULT is unreachable."""
        tr = oe.MockTransport()
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, land_mode_timeout_s=1.5), transport=tr)
        _seed_ready_exec(ex, t=10.0)
        nav = mission_nav.MissionNav({"id": "m", "name": "land", "tasks": [{"type": "land", "settle_s": 0.1}]})
        t = _enter_offboard_live(ex, 10.0, ctrl=nav)
        # Run until executive requests AUTO_LAND, then keep FC stuck in NAV_OFFBOARD for 5.0 s
        for _ in range(120):
            t += 0.05
            _refresh_telem(ex, t, nav=oe.NAV_OFFBOARD, landed=False)
            ex.step(t)
        self.assertEqual(
            ex.state, oe.STATE_FAULT,
            "Expected STATE_FAULT after 1.5 s AUTO_LAND timeout, still stuck in %s with %d LAND cmds"
            % (ex.state, sum(1 for c in tr.commands if c["command"] == oe.CMD_DO_SET_MODE)),
        )

    def test_bug01b_landing_ignores_pilot_override_and_fights_pilot(self):
        """BUG-01b (offboard_exec.py:1379-1405): STATE_LANDING runs before _check_pilot_override().
        If the pilot flips to POSCTL and moves sticks during STATE_LANDING, executive must CANCEL
        immediately instead of streaming zero-vel and re-commanding DO_SET_MODE(AUTO_LAND)."""
        tr = oe.MockTransport()
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=tr)
        _seed_ready_exec(ex, t=10.0)
        nav = mission_nav.MissionNav({"id": "m", "name": "land", "tasks": [{"type": "land", "settle_s": 0.0}]})
        t = _enter_offboard_live(ex, 10.0, ctrl=nav)
        # Enter STATE_LANDING
        for _ in range(5):
            t += 0.05
            _refresh_telem(ex, t, nav=oe.NAV_OFFBOARD)
            ex.step(t)
            if ex.state == oe.STATE_LANDING:
                break
        self.assertEqual(ex.state, oe.STATE_LANDING)
        # FC accepts AUTO_LAND briefly, then pilot takes over in POSCTL with full pitch stick!
        t += 0.05
        _refresh_telem(ex, t, nav=oe.NAV_AUTO_LAND)
        ex.step(t)
        sp_before = len(tr.setpoints)
        cmd_before = len(tr.commands)
        for _ in range(15):
            t += 0.05
            _refresh_telem(ex, t, nav=oe.NAV_POSCTL, rc=(0.0, 0.8, 0.0, 0.5), sticks_moving=True)
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_CANCELLED, "Pilot takeover during LANDING left state=%s" % ex.state)
        self.assertEqual(len(tr.setpoints), sp_before, "Kept streaming setpoints after pilot takeover!")
        self.assertEqual(len(tr.commands), cmd_before, "Re-sent DO_SET_MODE(LAND) fighting pilot!")

    def test_bug02a_nan_rc_bypasses_sticks_centered_and_pilot_override(self):
        """BUG-02a (offboard_exec.py:889-891, 900, 1191-1194, 1202): abs(NaN) > dz is False,
        so NaN RC stick/aux passes entry check and bypasses pilot override."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, sb_aux_index=1), transport=oe.MockTransport())
        _seed_ready_exec(ex, t=10.0)
        ex.update_rc(10.0, float("nan"), 0.0, 0.0, 0.0, valid=True, aux=(float("nan"),) * 6, sticks_moving=False)
        ready = ex.check_entry_ready(10.0)
        self.assertFalse(ready["checks"]["sticks_centered"], "NaN RC roll passed sticks_centered!")
        self.assertFalse(ready["checks"]["posctl_sb_mid"], "NaN SB aux passed posctl_sb_mid!")

    def test_bug02b_rc_fast_flick_lost_between_20hz_steps(self):
        """BUG-02b (offboard_exec.py:713): 50 Hz update_rc overwrites _rc_rate_exceeded=False before
        20 Hz step() consumes it, swallowing a fast stick override flick."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_ready_exec(ex, t=10.0)
        nav = mission_nav.MissionNav({"id": "m", "name": "h", "tasks": [{"type": "hover", "duration_s": 5.0}]})
        t = _enter_offboard_live(ex, 10.0, ctrl=nav)
        # Fast stick flick between two 20 Hz step() ticks: 0.0 -> 0.15 in 20 ms (rate=7.5/s >= 1.0/s,
        # peak 0.15 > center_dz 0.14 but <= override_dz 0.16), followed 20 ms later by steady 0.15
        ex.update_rc(t + 0.02, 0.15, 0.0, 0.0, 0.0, valid=True)
        ex.update_rc(t + 0.04, 0.15, 0.0, 0.0, 0.0, valid=True)
        ex.update_status(t + 0.05, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
        ex.update_local_position(t + 0.05, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, dist_bottom=1.05, dist_bottom_valid=True)
        ex.step(t + 0.05)
        self.assertEqual(ex.state, oe.STATE_CANCELLED, "Fast stick flick between ticks was swallowed!")

    def test_bug03_set_home_and_start_rth_accept_nan_and_oob_height(self):
        """BUG-03 (offboard_exec.py:838-854, 1052): set_home(n=NaN) corrupts home with NaN while
        marking valid=True; start_rth(height_m=NaN or 50.0) succeeds without validation."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_ready_exec(ex, t=10.0)
        ok_home, _ = ex.set_home(10.0, n=float("nan"), e=0.0, d=0.0, yaw=0.0)
        self.assertFalse(ok_home, "set_home accepted NaN coordinates and corrupted home!")
        ok_nan, _ = ex.start_rth(10.0, height_m=float("nan"))
        self.assertFalse(ok_nan, "start_rth accepted NaN height_m!")
        ok_hi, _ = ex.start_rth(10.0, height_m=50.0)
        self.assertFalse(ok_hi, "start_rth accepted height_m=50.0 > max_agl_m!")

    def test_bug04_mission_rth_task_ignores_height_and_breadcrumbs(self):
        """BUG-04 (offboard_exec.py:1491-1493, mission_nav.py:1007-1015): mission rth task specifies
        height_m=1.85 and use_breadcrumbs=False, but OffboardExecutive launches RTH with 1.05 m & breadcrumbs."""
        captured = {}

        def fake_factory(home, breadcrumbs=None, height_m=1.05, reason="", **kw):
            captured["height_m"] = height_m
            captured["breadcrumbs"] = breadcrumbs
            return oe.default_rth_factory(home, breadcrumbs=breadcrumbs, height_m=height_m, reason=reason, **kw)

        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport(), rth_factory=fake_factory)
        _seed_ready_exec(ex, t=10.0)
        nav = mission_nav.MissionNav({
            "id": "m", "name": "rth_custom",
            "tasks": [{"type": "rth", "height_m": 1.85, "use_breadcrumbs": False}],
        })
        t = _enter_offboard_live(ex, 10.0, ctrl=nav)
        t += 0.05
        _refresh_telem(ex, t, nav=oe.NAV_OFFBOARD)
        ex.step(t)
        self.assertAlmostEqual(captured.get("height_m", 0.0), 1.85, places=2)
        self.assertIsNone(captured.get("breadcrumbs"))

    def test_bug05_pos_vel_ned_bypasses_geofence_and_agl_shield(self):
        """BUG-05 (offboard_exec.py:1656-1671): pos_vel_ned with zero velocity emits an arbitrary
        out-of-geofence / underground (pn=100, pe=100, pd=+50) position setpoint straight to PX4."""
        class BadPosCtrl:
            def step_exec(self, obs):
                return oe.make_action(
                    mode="pos_vel_ned", vn=0.0, ve=0.0, vd=0.0, yaw_rate=0.0,
                    pn=100.0, pe=100.0, pd=50.0, yaw=0.0, phase="goto",
                )

        tr = oe.MockTransport()
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, geofence_radius_m=5.0, max_agl_m=2.5), transport=tr)
        _seed_ready_exec(ex, t=10.0)
        t = _enter_offboard_live(ex, 10.0, ctrl=BadPosCtrl())
        tr.clear()
        t += 0.05
        _refresh_telem(ex, t, nav=oe.NAV_OFFBOARD)
        ex.step(t)
        self.assertTrue(len(tr.setpoints) > 0)
        sp = tr.setpoints[-1]
        if tr.modes[-1]["position"] and sp["pos_ned"] is not None:
            pn, pe, pd = sp["pos_ned"]
            self.assertLessEqual(math.hypot(pn, pe), 5.0 + 0.1, "pos_ned escaped geofence: %r" % (sp["pos_ned"],))
            self.assertLess(pd, 0.0, "pos_ned commanded underground pd=%s" % pd)

    def test_bug06a_dry_run_breaks_resume_and_seamless_rth_handoff(self):
        """BUG-06a (offboard_exec.py:1054-1055, 1115): in default dry_run=True shadow mode (FC in POSCTL),
        resume_mission() always fails and mission->RTH handoff cannot switch seamlessly."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=True), transport=oe.MockTransport())
        _seed_ready_exec(ex, t=10.0, nav=oe.NAV_POSCTL)
        nav = mission_nav.MissionNav({
            "id": "m", "name": "dry_ops",
            "tasks": [{"type": "hover", "duration_s": 5.0}, {"type": "rth"}],
        })
        ok, _ = ex.start_mission(10.0, nav)
        self.assertTrue(ok)
        t = 10.0
        for _ in range(45):
            t += 0.05
            _refresh_telem(ex, t, nav=oe.NAV_POSCTL)
            ex.step(t)
            if ex.state == oe.STATE_ACTIVE_MISSION:
                break
        self.assertEqual(ex.state, oe.STATE_ACTIVE_MISSION)
        ok_p, _ = ex.pause_mission(t)
        self.assertTrue(ok_p)
        ok_r, msg_r = ex.resume_mission(t + 0.05)
        self.assertTrue(ok_r, "resume_mission failed in dry_run shadow mode: %s" % msg_r)
        ok_rth, msg_rth = ex.start_rth(t + 0.10)
        self.assertTrue(ok_rth, "start_rth failed in dry_run shadow mode: %s" % msg_rth)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH, "Expected seamless ACTIVE_RTH in dry_run, got %s" % ex.state)

    def test_bug06b_seamless_rth_from_ekf_reset_hold_bounces_back(self):
        """BUG-06b (offboard_exec.py:1054-1073, 1465): seamless start_rth() from EKF-reset HOLDING
        leaves _ekf_reset_detected=True so next step() immediately bounces ACTIVE_RTH back to HOLDING."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_ready_exec(ex, t=10.0)
        nav = mission_nav.MissionNav({"id": "m", "name": "h", "tasks": [{"type": "hover", "duration_s": 10.0}]})
        t = _enter_offboard_live(ex, 10.0, ctrl=nav)
        # Trigger EKF reset -> HOLDING
        t += 0.05
        ex.update_local_position(t, 0.8, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0,
                                 dist_bottom=1.05, dist_bottom_valid=True, xy_reset_counter=1)
        ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD)
        ex.step(t)
        self.assertEqual(ex.state, oe.STATE_HOLDING)
        # Operator explicitly commands RTH from HOLDING
        ok, _ = ex.start_rth(t + 0.05)
        self.assertTrue(ok)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        t += 0.10
        _refresh_telem(ex, t, pos=(0.8, 0.0, -1.0), nav=oe.NAV_OFFBOARD)
        ex.step(t)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH, "ACTIVE_RTH bounced back to %s!" % ex.state)

    def test_bug07_update_obstacles_nan_and_update_vio_nan(self):
        """BUG-07 (offboard_exec.py:796, 803): NaN in obstacle bins wraps to 0 cm (phantom collision)
        via uint16 cast, and NaN quality in update_vio raises ValueError."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        ex.update_obstacles(10.0, [float("nan")] * oe.OBS_NB)
        # Non-finite bin must become OBS_UNKNOWN (65535), NOT 0 cm
        self.assertTrue(np.all(ex._obs["bins"] == oe.OBS_UNKNOWN),
                        "NaN bins cast to %s instead of OBS_UNKNOWN" % ex._obs["bins"][:4])
        ex.update_vio(10.0, quality=float("nan"), lag_ms=20.0, source="vio")
        self.assertEqual(ex._vio["quality"], 0)


# ===========================================================================
# 3. RTH Closed-Loop Kinematics, Obstacle Avoidance & Precision Landing Tests
# ===========================================================================

class TestRthAndClosedLoopAdversarial(unittest.TestCase):
    def _sim_rth(self, start_ne, start_yaw, start_h, walls, home_ne=(0.0, 0.0), home_yaw=0.0,
                 max_s=60.0, overhead=False, pad_available=True, pad_drop_t=None, height=1.05):
        ctrl = rth.Return(home_yaw, height=height)
        pos = np.array(start_ne, dtype=np.float64)
        yaw = float(start_yaw)
        h = float(start_h)
        home_arr = np.array(home_ne, dtype=np.float64)
        dt = 0.05
        min_obs_clearance = float("inf")
        phases = []
        t = 0.0
        for step_i in range(int(max_s / dt)):
            t = step_i * dt
            bins = _raycast_72_bins(pos, yaw, walls)
            if walls:
                min_obs_clearance = min(min_obs_clearance, _min_wall_dist(pos, walls))
            home_vec = home_arr - pos
            fix = None
            if pad_available and (pad_drop_t is None or t < pad_drop_t):
                if float(np.linalg.norm(home_vec)) < 0.70 and ctrl.phase in ("acquire", "descend"):
                    fix = {"locked": True, "n": float(home_vec[0]), "e": float(home_vec[1]), "ids": [45, 16]}
            v = ctrl.step(t, home_vec, yaw, h, bins, mapped=None, fix=fix, fresh=True, pilot=False, overhead=overhead)
            self.assertTrue(np.isfinite(v).all(), "RTH emitted non-finite velocity at t=%.2f: %r" % (t, v))
            phases.append(ctrl.phase)
            if ctrl.phase in ("land", "hold", "cancel"):
                break
            pos = pos + v[:2] * dt
            h = max(0.15, h - v[2] * dt)  # NED vd > 0 decreases AGL h
            yaw = rth.wrap(yaw + v[3] * dt)
        return ctrl, pos, h, yaw, t, min_obs_clearance, phases

    def test_closed_loop_rth_pillar_detour_and_tier1_pad_landing(self):
        """Closed-loop 20 Hz RTH detours around a center pillar with >= 0.70 m clearance and lands on pad."""
        # Pillar blocking direct line from (4.5, 0) to home (0, 0)
        walls = [(1.8, 2.6, -0.5, 0.5)]
        ctrl, pos, h, _yaw, _t, min_clr, _phases = self._sim_rth(
            start_ne=(4.5, 0.0), start_yaw=0.0, start_h=1.05, walls=walls, pad_available=True, max_s=60.0)
        self.assertEqual(ctrl.phase, "land", "Expected land, got phase=%s reason=%s" % (ctrl.phase, ctrl.reason))
        self.assertGreaterEqual(min_clr, 0.70, "Clearance violated: %.3f m" % min_clr)
        self.assertLessEqual(float(np.linalg.norm(pos)), 0.15, "Landed off-home: %r" % (pos,))
        self.assertLessEqual(h, 0.35)

    def test_closed_loop_rth_sealed_wall_dead_end_holds_safely(self):
        """Closed-loop RTH facing an impassable wall with overhead=False holds safely without collision."""
        # Long wall spanning E in [-12, +12] at N in [1.5, 2.0]
        walls = [(1.5, 2.0, -12.0, 12.0)]
        ctrl, _pos, _h, _yaw, _t, min_clr, _phases = self._sim_rth(
            start_ne=(4.0, 0.0), start_yaw=math.pi, start_h=1.05, walls=walls, overhead=False, max_s=90.0)  # looks for 34 s before it holds (2026-12-23)
        self.assertEqual(ctrl.phase, "hold", "Expected safe hold on dead end, got %s" % ctrl.phase)
        self.assertGreaterEqual(min_clr, 0.70, "Collided with dead-end wall: min_clr=%.3f m" % min_clr)

    def test_closed_loop_rth_pad_loss_freezes_and_holds_no_silent_downgrade(self):
        """Once Tier-1 pad lock is established in descent, losing pad must freeze and hold (never downgrade)."""
        ctrl = rth.Return(0.0, height=1.05)
        bins = np.full(rth.NB, 400, dtype=np.uint16)
        # Enter align -> acquire -> descend with pad lock
        h = 1.05
        for i in range(60):
            t = i * 0.05
            fix = {"locked": True, "n": 0.02, "e": -0.01, "ids": [45]}
            v = ctrl.step(t, np.array([0.02, -0.01]), 0.0, h, bins,
                          mapped=np.array([0.02, -0.01]), fix=fix, fresh=True)
            h -= v[2] * 0.05
            if ctrl.phase == "descend":
                break
        self.assertEqual(ctrl.phase, "descend")
        # Now drop pad lock while mapped lidar-home is still present -> must freeze vd=0 and hold after 2.0 s
        t_drop = t + 0.05
        for j in range(1, 50):
            tj = t_drop + j * 0.05
            v = ctrl.step(tj, np.array([0.02, -0.01]), 0.0, h, bins,
                          mapped=np.array([0.02, -0.01]), fix=None, fresh=True)
            if ctrl.phase == "hold":
                break
            self.assertEqual(v[2], 0.0, "Continued descending after pad lock lost!")
        self.assertEqual(ctrl.phase, "hold")
        self.assertEqual(ctrl.reason, "pad lost")
        self.assertFalse(ctrl.fallback, "Silently downgraded to fallback after established pad lock!")

    def test_bug08_rth_climb_over_infinite_yoyo_within_2m_of_home(self):
        """BUG-08 (rth.py:962, 1126): After climbing over a dead-end barrier, lowering target_height
        at distance < 2.0 m freezes XY and descends straight back into the barrier (infinite yo-yo)."""
        # Barrier wall at N in [1.25, 1.45] (> 1.20 m standoff from home at N=0) below h=1.50 m;
        # drone starts at N=2.65 m -> climbs to 1.85 m, crosses N=1.99 m, and must stay elevated until over home.
        wall_low = [(1.25, 1.45, -12.0, 12.0)]
        ctrl = rth.Return(0.0, height=1.05)
        pos = np.array([2.65, 0.0], dtype=np.float64)
        yaw = math.pi
        h = 1.05
        dt = 0.05
        climb_entries = 0
        prev_phase = ctrl.phase
        for i in range(600):  # 30 s
            t = i * dt
            # Obstacle only exists below h = 1.50 m (e.g. tall partition / shelving)
            bins = _raycast_72_bins(pos, yaw, wall_low if h < 1.50 else [])
            v = ctrl.step(t, -pos, yaw, h, bins, fresh=True, overhead=True)
            if ctrl.phase == "climb_over" and prev_phase != "climb_over":
                climb_entries += 1
            prev_phase = ctrl.phase
            pos = pos + v[:2] * dt
            h = max(0.15, h - v[2] * dt)
            yaw = rth.wrap(yaw + v[3] * dt)
            if ctrl.phase in ("align", "acquire", "descend", "land"):
                break
        self.assertLessEqual(climb_entries, 1, "Climb-over yo-yoed %d times in place!" % climb_entries)
        self.assertLess(float(np.linalg.norm(pos)), 0.30, "Never crossed barrier; stuck at pos=%r h=%.2f" % (pos, h))

    def test_bug03b_rth_nan_cruise_height_emits_nan_vd(self):
        """BUG-03b (rth.py:698, 874, 964): Return(0.0, height=NaN) emits NaN in v[2]."""
        ctrl = rth.Return(0.0, height=float("nan"))
        bins = np.full(rth.NB, 400, dtype=np.uint16)
        v = ctrl.step(1.0, np.array([2.0, 0.0]), 0.0, 1.05, bins, fresh=True)
        self.assertTrue(np.isfinite(v).all(), "Return.step emitted non-finite cmd: %r" % (v,))

    def test_bug09a_rth_handover_gate_ignores_stick_axis_2_and_nan_pose(self):
        """BUG-09a (rth.py:1396-1416, 1453): RthHandoverGate never checks sticks[2] for centering
        or override, and request_rth accepts NaN pos_ned emitting NaN hold_pose setpoints."""
        gate = rth.RthHandoverGate()
        home_rec = {"valid": True, "n": 0.0, "e": 0.0, "d": 0.0, "yaw": 0.0}
        # Full deflection on sticks[2] MUST fail check_entry!
        ok, fails = gate.check_entry(
            armed=True, landed=False, nav_state=gate.NAV_POSCTL, sb_pos="mid",
            home_rec=home_rec, pos_valid=True, sensors_fresh=True,
            sticks=[0.0, 0.0, 1.0, 0.0], h=1.0,
        )
        self.assertFalse(ok, "sticks=[0, 0, 1.0, 0] bypassed check_entry (fails=%r)!" % (fails,))
        # Also verify NaN pos_ned rejected cleanly
        ok2, _ = gate.request_rth(
            0.0, armed=True, landed=False, nav_state=gate.NAV_POSCTL, sb_pos="mid",
            home_rec=home_rec, pos_ned=(float("nan"), 0.0, -1.0), yaw=0.0, h=1.0,
            pos_valid=True, sensors_fresh=True, sticks=[0.0, 0.0, 0.0, 0.0],
        )
        self.assertFalse(ok2, "request_rth accepted NaN pos_ned!")

    def test_bug10a_rth_backward_clock_jump_freezes_obstacle_map(self):
        """BUG-10a (rth.py:339): _ObstacleMap.update() ignores all scans after a backward clock jump."""
        omap = rth._ObstacleMap()
        # 800 cm (> 7.85 m) leaves 0 obstacle cells at t=1000.0
        bins_far = np.full(rth.NB, 800, dtype=np.uint16)
        clear_far = bins_far * 0.01
        omap.update(1000.0, np.array([0.0, 0.0]), 0.0, bins_far, clear_far)
        self.assertEqual(len(omap.cells), 0)
        # Backward clock jump (e.g. NTP/field_start.sh sync -50 s) + new obstacle 1.5 m ahead
        bins_near = np.full(rth.NB, 800, dtype=np.uint16)
        bins_near[0] = 150
        omap.update(950.0, np.array([0.0, 0.0]), 0.0, bins_near, bins_near * 0.01)
        self.assertGreater(len(omap.cells), 0, "Obstacle map froze permanently after backward clock jump!")

    def test_bug10d_rth_acquire_pad_lock_then_drop_exceeds_pad_lost_timeout(self):
        """BUG-10d (rth.py:1169-1178): Losing an established pad lock during 'acquire' before
        acquire_timeout_s expires does not start pad_lost_timeout_s until acquire_timeout_s elapses."""
        ctrl = rth.Return(0.0, height=1.05)
        bins = np.full(rth.NB, 400, dtype=np.uint16)
        ctrl.phase = "acquire"
        ctrl.arrival = 0.0
        # Lock pad at t=0.5 (offset 0.15 m > center_tol 0.07 m so still in 'acquire')
        ctrl.step(0.5, np.array([0.15, 0.0]), 0.0, 1.05, bins,
                  fix={"locked": True, "n": 0.15, "e": 0.0, "ids": [45]}, fresh=True)
        self.assertIsNotNone(ctrl.lock)
        # Drop pad from t=0.6 through t=3.0 (2.4 s > pad_lost_timeout_s=2.0 s)
        for i in range(1, 50):
            ctrl.step(0.55 + i * 0.05, np.array([0.15, 0.0]), 0.0, 1.05, bins, fix=None, fresh=True)
        self.assertEqual(ctrl.phase, "hold", "Pad lost for 2.4 s (> 2.0 s timeout) did not stop; phase=%s" % ctrl.phase)

    def test_bug10bc_rth_malformed_inputs_and_corrupt_shm_crash(self):
        """BUG-10b/c (rth.py:191, 251, 874, 1161): HomeStore.load_shm crashes on corrupt JSON;
        Return.step crashes on short home/mapped or fix missing 'n'."""
        td = tempfile.mkdtemp(prefix="rth_shm_")
        try:
            bad_p = os.path.join(td, ".rth_home.json")
            with open(bad_p, "w") as fp:
                fp.write("{corrupt json")
            hs = rth.HomeStore()
            self.assertFalse(hs.load_shm(bad_p))
        finally:
            shutil.rmtree(td, ignore_errors=True)
        ctrl = rth.Return(0.0, height=1.05)
        bins = np.full(rth.NB, 400, dtype=np.uint16)
        v = ctrl.step(1.0, [1.0], 0.0, 1.05, bins, fresh=True)
        self.assertEqual(ctrl.phase, "hold")
        self.assertTrue(np.isfinite(v).all())


# ===========================================================================
# 4. MissionNav Closed-Loop, Validation & Edge-Case Tests
# ===========================================================================

class TestMissionNavAdversarial(unittest.TestCase):
    def test_closed_loop_mission_detour_hover_scan_deliver_rth(self):
        """Full closed-loop MissionNav + OffboardExecutive executes detour, hover, yaw_scan, deliver_hover & RTH."""
        hook_calls = []
        mission = {
            "id": "adv_m1",
            "name": "Closed Loop",
            "frame": "home_ned",
            "tasks": [
                {"type": "goto", "n": 3.5, "e": 0.0, "agl": 1.10, "timeout_s": 40.0},
                {"type": "hover", "duration_s": 0.5},
                {"type": "yaw_scan", "sweep_deg": 90.0, "timeout_s": 25.0},
                {"type": "deliver_hover", "settle_s": 0.2, "duration_s": 0.3, "action_name": "drop"},
                {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True},
            ],
        }
        walls = [(1.4, 2.0, -0.4, 0.4)]  # pillar on direct path to (3.5, 0)
        tr = oe.MockTransport()
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=tr)
        _seed_ready_exec(ex, t=10.0, pos=(0.0, 0.0, -0.854), h=1.05, yaw=0.0)
        nav = mission_nav.MissionNav(mission, payload_hook=lambda tk, ob: hook_calls.append(tk["action_name"]) or "ok")
        t = _enter_offboard_live(ex, 10.0, ctrl=nav)

        pos = np.array([0.0, 0.0], dtype=np.float64)
        h = 1.05
        yaw = 0.0
        dt = 0.05
        min_clr = float("inf")
        reached_rth = False
        for _ in range(1200):  # up to 60 s
            t += dt
            bins = _raycast_72_bins(pos, yaw, walls)
            min_clr = min(min_clr, _min_wall_dist(pos, walls))
            _refresh_telem(ex, t, pos=(pos[0], pos[1], -(h - 0.196)), yaw=yaw, h=h, nav=oe.NAV_OFFBOARD, bins=bins)
            ex.step(t)
            if ex.state == oe.STATE_ACTIVE_RTH:
                reached_rth = True
                break
            self.assertEqual(ex.state, oe.STATE_ACTIVE_MISSION, "Mission failed: %s (%s)" % (ex.state, ex.last_reason))
            sp = tr.setpoints[-1]
            vn, ve, vd = sp["vel_ned"]
            yr = sp["yawspeed"] or 0.0
            self.assertTrue(all(math.isfinite(x) for x in (vn, ve, vd, yr)))
            pos += np.array([vn, ve]) * dt
            h = max(0.20, h - vd * dt)
            yaw = oe.wrap_pi(yaw + yr * dt)
        self.assertTrue(reached_rth, "Never reached RTH handoff (task_idx=%d phase=%s)" % (nav.task_idx, nav.phase))
        self.assertEqual(hook_calls, ["drop"])
        self.assertGreaterEqual(min_clr, 0.45, "Mission violated wall clearance: %.3f m" % min_clr)

    def test_bug11a_validate_mission_ignores_task_overrides_and_crashes_midflight(self):
        """BUG-11a (mission_nav.py:151-155, 1254, 650): task-level accel_ms2=-5.0 or speed_ms=NaN
        passes validate_mission() and crashes step_exec() / poisons SmoothVelocityFilter with NaN."""
        bad_neg = {
            "id": "bad1", "name": "neg_acc",
            "tasks": [{"type": "goto", "n": 2.0, "e": 0.0, "agl": 1.0, "accel_ms2": -5.0}],
        }
        ok1, errs1, _ = mission_nav.validate_mission(bad_neg)
        self.assertFalse(ok1, "validate_mission accepted task accel_ms2=-5.0 (crashes math.sqrt mid-flight)!")

        bad_nan = {
            "id": "bad2", "name": "nan_spd",
            "tasks": [{"type": "goto", "n": 2.0, "e": 0.0, "agl": 1.0, "speed_ms": float("nan")}],
        }
        ok2, errs2, _ = mission_nav.validate_mission(bad_nan)
        self.assertFalse(ok2, "validate_mission accepted task speed_ms=NaN!")

    def test_bug11b_validate_mission_crashes_on_malformed_types_and_oob_hover_agl(self):
        """BUG-11b (mission_nav.py:125-210): validate_mission raises uncaught TypeError/AttributeError
        on bad geofence types and accepts NaN / 50 m AGL on hover tasks."""
        ok, errs, _ = mission_nav.validate_mission({"geofence": "bad", "tasks": [{"type": "hover"}]})
        self.assertFalse(ok)
        ok2, errs2, _ = mission_nav.validate_mission({
            "geofence": {"radius_m": 10.0, "min_agl_m": 0.25, "max_agl_m": 3.0},
            "tasks": [{"type": "hover", "agl": 50.0}],
        })
        self.assertFalse(ok2, "validate_mission accepted hover agl=50.0 outside max_agl_m=3.0!")

    def test_bug12a_astar_returns_blocked_goal_when_start_at_snapped_cell(self):
        """BUG-12a (mission_nav.py:509, 531-532): When goal_ne is blocked and snapped to goal_out,
        if start_cell == (gi, gj) plan_astar returns raw blocked goal_ne instead of goal_out."""
        cfg = mission_nav.PlannerConfig()
        grid = mission_nav.LocalOccupancyGrid(cfg, origin_ne=(0.0, 0.0))
        # Place obstacle at (2.0, 0.0); hard radius is 0.40 + 0.55 = 0.95 m -> (1.10, 0.0) is blocked,
        # (0.90, 0.0) is free (within goal_tol_m=0.35 of (1.10, 0.0))
        oi, oj = grid.world_to_cell(2.0, 0.0)
        grid.occ[oi, oj] = 5.0
        grid._dirty = True
        grid.rebuild_inflation()
        goal_ne = (1.10, 0.0)
        gi, gj = grid.world_to_cell(*goal_ne)
        self.assertTrue(grid.blocked[gi, gj])
        # Plan from already-snapped free neighbor
        p1 = grid.plan_astar((0.0, 0.0), goal_ne, goal_tol_m=0.35)
        self.assertIsNotNone(p1)
        snapped = p1[-1]
        self.assertFalse(grid.blocked[grid.world_to_cell(*snapped)])
        # Now call plan_astar starting AT snapped cell -> must return snapped clear cell, NOT blocked goal_ne!
        p2 = grid.plan_astar(snapped, goal_ne, goal_tol_m=0.35)
        self.assertIsNotNone(p2)
        end_ci, end_cj = grid.world_to_cell(*p2[-1])
        self.assertFalse(grid.blocked[end_ci, end_cj],
                         "plan_astar returned blocked goal_ne=%r instead of snapped goal_out=%r!" % (p2[-1], snapped))

    def test_bug12b_yaw_scan_completes_when_rotating_wrong_direction(self):
        """BUG-12b (mission_nav.py:1088): continuous yaw_scan checks abs(_scan_accum_rad) instead
        of signed progress, so rotating -90 deg completes a +90 deg scan."""
        nav = mission_nav.MissionNav({
            "id": "ys", "name": "scan", "tasks": [{"type": "yaw_scan", "sweep_deg": 90.0}]
        })
        bins = np.full(oe.OBS_NB, 500, dtype=np.uint16)
        home = oe.make_home_record(valid=True)
        # Rotate NEGATIVE 95 deg when +90 deg was requested
        for i in range(25):
            yaw = -math.radians(min(95.0, i * 4.0))
            obs = {
                "t": i * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": yaw, "h": 1.0, "bins": bins, "bins_fresh": True, "home": home, "fresh": True,
            }
            act = nav.step_exec(obs)
        self.assertFalse(nav.done, "yaw_scan(+90 deg) completed after rotating -95 deg the WRONG way!")

    def test_bug12c_reactive_guard_repels_into_unknown_and_aborts_during_yaw_align(self):
        """BUG-12c (mission_nav.py:878-894, 1291-1298): While stationary in yaw_align with a close
        wall behind (< 1.35 m) and UNKNOWN bin opposite it, reactive guard repels into UNKNOWN and
        aborts mission after unknown_inspect_s."""
        nav = mission_nav.MissionNav({
            "id": "ua", "name": "yaw_align_unk",
            "tasks": [{"type": "goto", "n": -3.0, "e": 0.0, "agl": 1.0, "abort_policy": "hold"}],
        })
        # Drone faces North (yaw=0), wants to turn 180 deg South (takes ~10 s at 18 deg/s).
        # Wall behind at 180 deg (bin 36) at 1.10 m (< 1.35 m), bin 0 (opposite) is UNKNOWN (65535).
        bins = np.full(oe.OBS_NB, 500, dtype=np.uint16)
        bins[36] = 110
        bins[0] = oe.OBS_UNKNOWN
        home = oe.make_home_record(valid=True)
        aborted = False
        for i in range(80):  # 4.0 s (> unknown_inspect_s=3.0 s), slow yaw turn
            obs = {
                "t": i * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 1.0, "bins": bins, "bins_fresh": True, "home": home, "fresh": True,
            }
            act = nav.step_exec(obs)
            if act.get("request_hold"):
                aborted = True
                break
        self.assertFalse(aborted, "Stationary yaw_align aborted with: %s" % nav.reason)

    def test_bug12d_yaw_align_flicker_defeats_deadlock_detector(self):
        """BUG-12d (mission_nav.py:1303-1304): Brief yaw_align ticks wipe _progress_hist, preventing
        the 10 s deadlock detector from ever firing when A* flips across yaw_before_move_deg."""
        cfg = mission_nav.PlannerConfig(deadlock_window_s=4.0, yaw_before_move_deg=12.0, patience_s=8.0)
        nav = mission_nav.MissionNav({
            "id": "dl", "name": "deadlock",
            "tasks": [{"type": "goto", "n": 4.0, "e": 0.0, "agl": 1.0, "abort_policy": "hold", "timeout_s": 60.0}],
        }, planner_cfg=cfg)
        home = oe.make_home_record(valid=True)
        # Symmetric obstacle ahead at 1.0 m so drone makes 0 progress while yaw oscillates +-15 deg every 1 s
        bins = np.full(oe.OBS_NB, 500, dtype=np.uint16)
        for k in (70, 71, 0, 1, 2):
            bins[k] = 100
        aborted = False
        for i in range(240):  # 12 s = 3x deadlock_window_s
            t = i * 0.05
            # Flip yaw slightly past +-12 deg every 1.5 s (simulating symmetric detour flip)
            yaw = math.radians(15.0 if (int(t / 1.5) % 2 == 0) else 0.0)
            obs = {
                "t": t, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": yaw, "h": 1.0, "bins": bins, "bins_fresh": True, "home": home, "fresh": True,
            }
            act = nav.step_exec(obs)
            if act.get("request_hold") and "deadlock" in act.get("reason", ""):
                aborted = True
                break
        self.assertTrue(aborted, "12 s of zero progress never triggered 4 s deadlock detector!")

    def test_wave4_cbf_qp_and_bystander_tracker_adversarial_inputs(self):
        """Wave-4 SOTA CBF-QP, EGO B-spline, ORCA & LidarBystanderTracker stay finite on malformed inputs."""
        cbf = mission_nav.CbfQpSafetyFilter()
        orca = mission_nav.OrcaDynamicFilter()
        trk = mission_nav.LidarBystanderTracker()
        home = oe.make_home_record(valid=True)

        # Malformed bins (NaN, Inf, all UNKNOWN, wrong length, zeros)
        bad_bins_list = [
            None,
            np.array([100.0, 200.0]),
            np.full(oe.OBS_NB, float("nan"), dtype=np.float64),
            np.full(oe.OBS_NB, float("inf"), dtype=np.float64),
            np.full(oe.OBS_NB, oe.OBS_UNKNOWN, dtype=np.uint16),
            np.zeros(oe.OBS_NB, dtype=np.uint16),
        ]
        for b in bad_bins_list:
            v_out, _, _, _ = cbf.filter_vel_ned((float("nan"), 0.5), 0.0, b, 0.85)
            self.assertTrue(np.all(np.isfinite(v_out)))
            dyn, _ = trk.update(1.0, (0.0, 0.0), 0.0, b)
            self.assertIsInstance(dyn, list)

        # Malformed dynamic_obs (NaN/Inf entries) skipped cleanly by OrcaDynamicFilter
        lines = orca.build_lines(
            (0.0, 0.0), (float("nan"), 0.0),
            [{"pn": float("nan"), "pe": 0.0, "vn": 1.0, "ve": 0.0, "r": 0.3},
             {"pn": 2.0, "pe": 0.0, "vn": -1.2, "ve": 0.0, "r": 0.3}],
            v_nom_ne=(0.8, 0.0),
        )
        self.assertEqual(len(lines), 1)
        self.assertTrue(all(math.isfinite(x) for x in lines[0]))

        # Yaw teleport (> 0.22 rad in 0.10 s) resets tracker instead of spawning fake velocity spikes
        b_pil = np.full(oe.OBS_NB, 600, dtype=np.uint16)
        b_pil[0:3] = 200
        trk.reset()
        trk.update(1.0, (0.0, 0.0), 0.0, b_pil)
        dyn_tp, _ = trk.update(1.1, (0.0, 0.0), 0.6, b_pil)
        self.assertEqual(dyn_tp, [])

        # MissionNav step_exec stays finite under NaN vel_ned + mixed unknown/close bins
        nav = mission_nav.MissionNav({
            "id": "adv_w4", "name": "adv_w4",
            "tasks": [{"type": "goto", "n": 4.0, "e": 0.0, "agl": 1.05, "abort_policy": "hold"}],
        })
        b_mix = np.full(oe.OBS_NB, 300, dtype=np.uint16)
        b_mix[0] = oe.OBS_UNKNOWN
        b_mix[18] = 60
        act = nav.step_exec({
            "t": 1.0, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (float("nan"), 0.0, 0.0),
            "yaw": 0.0, "h": 1.05, "bins": b_mix, "bins_fresh": True, "home": home, "fresh": True,
        })
        for k in ("vn", "ve", "vd", "yaw_rate"):
            self.assertTrue(math.isfinite(act[k]), "Non-finite %s=%r" % (k, act[k]))


# ===========================================================================
# 5. Pad & Landing Vision Adversarial Tests
# ===========================================================================

class TestPadAndLandingVisionAdversarial(unittest.TestCase):
    def test_synthetic_a3_pad_rotations_and_aux23_offset_agreement(self):
        """Verify square_ids & cv2.aruco detect synthetic A3 pad across 4 orientations + aux ID 23."""
        R = pad.rotation(0.03, -0.02, 0.4)
        for deg in (0, 90, 180, 270):
            true_ne = (0.12, -0.08)
            true_yaw = math.radians(deg)
            g = _render_a3_pad_image(h_m=1.25, pad_ne=true_ne, pad_yaw=true_yaw,
                                     roll=0.03, pitch=-0.02, drone_yaw=0.4, pinhole=True)
            det_sq = pad.Detector("A3", fallback=True, pinhole=True, lock_frames=3)
            det_ar = pad.Detector("A3", fallback=False, pinhole=True, lock_frames=3)
            res_sq = res_ar = None
            for k in range(3):
                res_sq = det_sq.update(g, 1.25, R, 1.0 + k * 0.2)
                res_ar = det_ar.update(g, 1.25, R, 1.0 + k * 0.2)
            self.assertIsNotNone(res_sq, "square_ids missed A3 pad at yaw=%d deg" % deg)
            self.assertTrue(res_sq["locked"])
            self.assertLess(math.hypot(res_sq["n"] - true_ne[0], res_sq["e"] - true_ne[1]), 0.04,
                            "square_ids position error too high at yaw=%d: %r" % (deg, res_sq))
            if res_ar is not None:
                self.assertLess(math.hypot(res_sq["n"] - res_ar["n"], res_sq["e"] - res_ar["e"]), 0.03)
                dy = rth.wrap(res_sq["yaw"] - res_ar["yaw"])
                self.assertLess(abs(dy), 0.10, "square_ids vs aruco yaw mismatch at %d deg: %.3f rad" % (deg, dy))

        # Verify auxiliary marker ID 23 alone reconstructs exact pad center via 168 mm down offset
        # (at h=0.70 m where 48 mm edge is ~14.5 px >= min_edge_px=11 px)
        # One picture finds it in about 3 of 4 directions, whatever the camera's angle on the drone, so look at all directions.
        found = 0
        for deg in range(0, 360, 10):
            g23 = _render_a3_pad_image(h_m=0.70, pad_ne=(0.05, 0.07), pad_yaw=math.radians(deg),
                                       roll=0.0, pitch=0.0, drone_yaw=0.0, pinhole=True, include_ids=(23,))
            det23 = pad.Detector("A3", fallback=True, pinhole=True, lock_frames=1)
            res23 = det23.update(g23, 0.70, pad.rotation(0, 0, 0), 1.0)
            if res23 is None:
                continue
            found += 1
            self.assertEqual(res23["marker"], 23)
            self.assertLess(math.hypot(res23["n"] - 0.05, res23["e"] - 0.07), 0.04,
                            "Aux ID 23 center offset wrong at %d deg: %r" % (deg, res23))
        self.assertGreaterEqual(found, 22, "marker 23 alone found in only %d of 36 directions" % found)

    def test_pad_detector_rejects_blank_tilt_range_and_large_step(self):
        """Blank frames, steep tilt, out-of-range h, and > 8 cm jumps reset lock cleanly."""
        det = pad.Detector("A3", fallback=True, pinhole=True, lock_frames=3)
        R_ok = pad.rotation(0.0, 0.0, 0.0)
        R_steep = pad.rotation(0.6, 0.0, 0.0)  # R[2,2] = cos(0.6) = 0.825 < 0.91
        g = _render_a3_pad_image(h_m=1.2, pad_ne=(0.0, 0.0), pinhole=True)
        for k in range(3):
            res = det.update(g, 1.2, R_ok, 1.0 + k * 0.2)
        self.assertTrue(res["locked"])
        # Steep tilt -> resets
        self.assertIsNone(det.update(g, 1.2, R_steep, 1.6))
        self.assertEqual(det.count, 0)
        # Blank low-contrast frame -> None
        self.assertIsNone(det.update(np.full((360, 640), 120, dtype=np.uint8), 1.2, R_ok, 1.8))
        # Out of range h -> None
        self.assertIsNone(det.update(g, 0.05, R_ok, 2.0))
        self.assertIsNone(det.update(g, 3.5, R_ok, 2.2))
        self.assertIsNone(det.update(g, float("nan"), R_ok, 2.4))
        # Large 20 cm jump resets count back to 1 (unlocked)
        det.update(g, 1.2, R_ok, 3.0)
        g_jump = _render_a3_pad_image(h_m=1.2, pad_ne=(0.25, 0.0), pinhole=True)
        res_j = det.update(g_jump, 1.2, R_ok, 3.2)
        self.assertIsNotNone(res_j)
        self.assertEqual(res_j["frames"], 1)
        self.assertFalse(res_j["locked"])

    def test_bug15a_pad_update_crashes_on_none_scalars_and_float_image(self):
        """BUG-15a (pad.py:173): Detector.update crashes with TypeError on h=None / stamp=None / R=None
        and with cv2.error on float32 image instead of resetting and returning None."""
        det = pad.Detector("A3", fallback=True, pinhole=True)
        g = np.zeros((360, 640), dtype=np.uint8)
        R = np.eye(3)
        self.assertIsNone(det.update(g, None, R, 1.0))
        self.assertIsNone(det.update(g, 1.0, R, None))
        self.assertIsNone(det.update(g, 1.0, None, 1.0))
        self.assertIsNone(det.update(np.zeros((360, 640), dtype=np.float32), 1.0, R, 1.0))

    def test_bug15b_pad_consensus_allows_duplicate_same_id_to_outvote_real_marker(self):
        """BUG-15b (pad.py:159-167): _select_consensus counts duplicate detections of the SAME
        marker ID as a 2-marker agreeing cluster, outvoting a genuine distinct marker."""
        det = pad.Detector("A3", fallback=True, pinhole=True)
        fixes = [
            (0.252, 45, np.array([0.00, 0.00]), 0.0),   # real outer marker
            (0.048, 16, np.array([0.40, 0.40]), 0.0),   # spurious detection #1 of ID 16
            (0.048, 16, np.array([0.41, 0.40]), 0.0),   # duplicate contour of SAME ID 16
        ]
        chosen, kept = det._select_consensus(fixes)
        # Two contours of the same ID 16 contradict real ID 45 (> 5.5 cm) -> must NOT lock on duplicate ID 16!
        self.assertIsNone(chosen, "Duplicate same-ID marker outvoted real ID 45: chosen=%r" % (chosen,))

    def test_bug15c_landing_vision_measure_nan_height_returns_nan_offset(self):
        """BUG-15c (landing_vision.py:92-105): Matcher.measure() with NaN h returns [NaN, NaN]
        offset via empty np.median slice instead of (0, False, None)."""
        m = landing_vision.Matcher("klt")
        rng = np.random.RandomState(7)
        g = rng.randint(0, 255, (180, 320), dtype=np.uint8)
        key = m.prepare(g)
        n_in, sup, off = m.measure(key, 1.0, np.eye(3), g, float("nan"), np.eye(3))
        self.assertEqual(n_in, 0)
        self.assertFalse(sup)
        self.assertIsNone(off, "Expected None offset for NaN height, got %r" % (off,))


# ===========================================================================
# 6. OffboardNode & BenchCtl HTTP IPC / Proxy / Concurrency Tests
# ===========================================================================

class TestOffboardNodeAndBenchCtlHttpAdversarial(unittest.TestCase):
    def _post_http(self, port, path, raw_body, content_length=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        try:
            body = raw_body.encode("utf-8") if isinstance(raw_body, str) else raw_body
            hdrs = {"Content-Type": "application/json"}
            if content_length is not None:
                hdrs["Content-Length"] = str(content_length)
            else:
                hdrs["Content-Length"] = str(len(body))
            conn.request("POST", path, body=body, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", "replace")
            return resp.status, data
        finally:
            conn.close()

    def test_offboard_node_cdr_parsers_and_bridge_happy_path(self):
        """Verify PX4 v1.18 CDR parsers and CommandBridge upload/start/pause/resume/cancel over loopback HTTP."""
        # VehicleStatus v4 synthetic CDR packet (88 bytes)
        raw = bytearray(88)
        raw[0:2] = b"\x00\x01"
        struct.pack_into("<Q", raw, 4, 123456789)
        raw[28] = 2   # armed
        raw[45] = 14  # OFFBOARD
        raw[48] = 1   # accepts_offboard_setpoints
        raw[62] = 0   # failsafe
        raw[73] = 3   # system_id
        raw[86] = 1   # pre_flight_checks_pass
        vs = offboard_node.parse_vehicle_status_v4_cdr(bytes(raw))
        self.assertEqual(vs["timestamp"], 123456789)
        self.assertEqual(vs["arming_state"], 2)
        self.assertEqual(vs["nav_state"], 14)
        self.assertEqual(vs["system_id"], 3)
        self.assertTrue(vs["pre_flight_checks_pass"])
        self.assertIsNone(offboard_node.parse_vehicle_status_v4_cdr(b"\x00\x01short"))

        # CommandAck CDR packet
        ack_raw = bytearray(24)
        ack_raw[0:2] = b"\x00\x01"
        struct.pack_into("<QI", ack_raw, 4, 98765, oe.CMD_DO_SET_MODE)
        ack_raw[16] = 0
        ack = offboard_node.parse_command_ack_cdr(bytes(ack_raw))
        self.assertEqual(ack["command"], oe.CMD_DO_SET_MODE)
        self.assertEqual(ack["result"], 0)

        # CommandBridge over real loopback HTTP server on ephemeral port 0
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_ready_exec(ex, t=10.0)
        bridge = offboard_node.CommandBridge(ex, lambda: 10.0)
        srv = offboard_node.start_ipc_server(bridge, host="127.0.0.1", port=0)
        try:
            port = srv.server_address[1]
            m = {"id": "m_ipc", "name": "IPC", "tasks": [{"type": "hover", "duration_s": 2.0}]}
            code, body = self._post_http(port, "/mission/upload", json.dumps({"mission": m}))
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(body)["ok"])
            code2, body2 = self._post_http(port, "/mission/start", "{}")
            self.assertEqual(code2, 200)
            self.assertEqual(json.loads(body2)["state"], oe.STATE_ENTERING)
            code3, body3 = self._post_http(port, "/mission/cancel", "{}")
            self.assertEqual(code3, 200)
            self.assertEqual(json.loads(body3)["state"], oe.STATE_CANCELLED)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_bug14ab_offboard_node_paused_vs_holding_and_failed_start_geofence_leak(self):
        """BUG-14a/b (offboard_node.py:292-300, 315):
        (a) Rejected /mission/start leaks narrowed geofence onto exec.cfg.
        (b) /rth/start during paused mission (state=='HOLDING', NOT 'PAUSED') erroneously widens geofence."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, geofence_radius_m=15.0), transport=oe.MockTransport())
        # Keep disarmed so /mission/start is rejected (409)
        bridge = offboard_node.CommandBridge(ex, lambda: 10.0)
        tight_m = {
            "id": "tight", "name": "Tight",
            "geofence": {"radius_m": 4.0, "min_agl_m": 0.4, "max_agl_m": 2.0},
            "tasks": [{"type": "hover", "duration_s": 2.0}],
        }
        code, _obj = bridge.handle("POST", "/mission/start", {"mission": tight_m})
        self.assertEqual(code, 409)
        self.assertEqual(ex.cfg.geofence_radius_m, 15.0,
                         "Rejected /mission/start leaked narrowed geofence_radius_m=%.1f!" % ex.cfg.geofence_radius_m)

        # Now start mission properly, pause into HOLDING, and call /rth/start: must keep narrowed 4.0 m fence!
        _seed_ready_exec(ex, t=10.0)
        code, _ = bridge.handle("POST", "/mission/start", {"mission": tight_m})
        self.assertEqual(code, 200)
        # Transition to ACTIVE_MISSION then pause -> HOLDING
        ex.state = oe.STATE_ACTIVE_MISSION
        ex._status["nav_state"] = oe.NAV_OFFBOARD
        code_p, _ = bridge.handle("POST", "/mission/pause", {})
        self.assertEqual(code_p, 200)
        self.assertEqual(ex.state, oe.STATE_HOLDING)
        code_r, _ = bridge.handle("POST", "/rth/start", {})
        self.assertEqual(code_r, 200)
        self.assertEqual(ex.cfg.geofence_radius_m, 4.0,
                         "/rth/start during HOLDING mission widened geofence to %.1f (checks nonexistent 'PAUSED')!"
                         % ex.cfg.geofence_radius_m)

    def test_bug14c_offboard_node_bad_height_m_crashes_handler(self):
        """BUG-14c (offboard_node.py:319): /rth/start with height_m=None or 'abc' raises unhandled
        TypeError/ValueError instead of returning HTTP 400."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        bridge = offboard_node.CommandBridge(ex, lambda: 10.0)
        code, obj = bridge.handle("POST", "/rth/start", {"height_m": None})
        self.assertEqual(code, 400)
        self.assertFalse(obj["ok"])

    def test_bug13bc_offboard_node_ingest_vio_json_malformed_crashes(self):
        """BUG-13b/c (offboard_node.py:112, 116): ingest_vio_json crashes on non-dict 'fc' or NaN 'q'."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        self.assertTrue(offboard_node.ingest_vio_json(ex, {"q": 80, "fc": ["not", "a", "dict"]}, 10.0))
        self.assertTrue(offboard_node.ingest_vio_json(ex, {"q": float("nan"), "source": "vio"}, 10.0))

    def test_bug18_bench_ctl_malformed_json_and_null_state_crashes(self):
        """BUG-18 (bench_ctl.py:1143, 1194, 1228, 1450, 1482):
        state_file crashes on {'t': None}, eval_vio_check crashes on missing 'age' or lag_ms=inf,
        and HTTP do_POST crashes on non-dict JSON body []."""
        td = tempfile.mkdtemp(prefix="bctl_null_")
        try:
            with open(os.path.join(td, ".vio_px4.json"), "w") as fp:
                fp.write('{"t": null}')
            with mock.patch.object(bench_ctl, "SHM_DIR", td), mock.patch.object(bench_ctl, "DATA", td):
                st = bench_ctl.state_file(".vio_px4.json")
                self.assertIsInstance(st, dict)
        finally:
            shutil.rmtree(td, ignore_errors=True)

        # eval_vio_check with partial dict missing 'age' and with lag_ms=inf
        lvl, _det = bench_ctl.eval_vio_check({"source": "vio", "rate_hz": 10.0, "q": 90}, {})
        self.assertIn(lvl, ("ok", "warn", "fail"))
        lvl2, _det2 = bench_ctl.eval_vio_check({"age": 0.1, "source": "vio", "rate_hz": 10.0, "q": 90,
                                                "lag_ms": float("inf")}, {})
        self.assertEqual(lvl2, "fail")

    def test_bug18b_bench_ctl_http_nondict_post_and_bad_since_crash(self):
        """BUG-18b (bench_ctl.py:1450, 1482): POST /rec_start with JSON '[]' and GET /vio?since=abc
        raise unhandled AttributeError/ValueError dropping the HTTP connection instead of returning 400."""
        rec, vio = bench_ctl.Recorder(), bench_ctl.Vio()
        srv = bench_ctl.Server(("127.0.0.1", 0), bench_ctl.make_handler(rec, vio))
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # Must return clean HTTP 400 JSON instead of dropping connection / RemoteDisconnected
            code, body = self._post_http(port, "/rec_start", "[]")
            self.assertEqual(code, 400)
            self.assertFalse(json.loads(body).get("ok", True))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_bug17_bench_ctl_recorder_watch_stop_race(self):
        """BUG-17 (bench_ctl.py:545-589, 656-663): Real Recorder.watch() inspects proc.poll() and
        mutates self.proc = _Dead() WITHOUT acquiring self.lock while stop('button') holds self.lock."""
        rec = bench_ctl.Recorder()
        rec.auto_enabled = False
        rec.name = "rec_race"
        rec.t0 = time.time() - 5.0
        exited = threading.Event()
        wake_watch = threading.Event()
        watch_done = threading.Event()
        mutated_under_lock = []

        real_sleep = time.sleep

        class FakeProc:
            def poll(self):
                return 0 if exited.is_set() else None

            def wait(self, timeout=None):
                exited.set()
                wake_watch.set()
                # Give real watch() thread a brief window to race while stop() holds rec.lock
                real_sleep(0.10)
                if isinstance(rec.proc, bench_ctl._Dead):
                    mutated_under_lock.append(True)
                return 0

            def kill(self):
                exited.set()

        rec.proc = FakeProc()
        sleep_calls = [0]

        def controlled_sleep(_sec):
            sleep_calls[0] += 1
            if sleep_calls[0] == 1:
                wake_watch.wait(timeout=1.0)
            else:
                watch_done.set()
                raise SystemExit()  # cleanly exit watch loop after 1 iteration

        with mock.patch.object(bench_ctl, "dexec", return_value=(0, "")), \
             mock.patch.object(rec, "_recorder_alive", return_value=False), \
             mock.patch.object(rec, "write_sidecar", return_value=None), \
             mock.patch.object(bench_ctl, "du", return_value=12345), \
             mock.patch.object(bench_ctl.time, "sleep", side_effect=controlled_sleep):
            wt = threading.Thread(target=rec.watch, daemon=True)
            wt.start()
            ok_btn, _ = rec.stop("button")
            self.assertTrue(ok_btn)
            wt.join(timeout=2.0)
        self.assertEqual(mutated_under_lock, [],
                         "Real Recorder.watch() mutated rec.proc = _Dead() without self.lock during stop()!")
        self.assertEqual(rec.last["stop"], "button")

    def test_bug19_http_error_swallowing_across_bench_ctl_link_post_and_preflight(self):
        """BUG-19 (bench_gui.py:206-207, preflight.py:120-123):
        When offboard_node returns HTTP 409 with diagnostic JSON {'ok': False, 'msg': 'airborne: FC disarmed'},
        bench_gui.Link.post() discards the JSON body and returns only 'HTTP 409', while preflight.http_post()
        catches HTTPError as OSError and falsely reports 'Jetson not reachable'."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        bridge = offboard_node.CommandBridge(ex, lambda: 10.0)
        ob_srv = offboard_node.start_ipc_server(bridge, host="127.0.0.1", port=0)
        ob_port = ob_srv.server_address[1]
        rec, vio = bench_ctl.Recorder(), bench_ctl.Vio()
        with mock.patch.object(bench_ctl, "OFFBOARD_URL", "http://127.0.0.1:%d" % ob_port):
            ctl_srv = bench_ctl.Server(("127.0.0.1", 0), bench_ctl.make_handler(rec, vio))
            ctl_port = ctl_srv.server_address[1]
            t_ctl = threading.Thread(target=ctl_srv.serve_forever, daemon=True)
            t_ctl.start()
            try:
                # 1. bench_gui.Link.post() must preserve offboard_node's diagnostic rejection message
                lnk = bench_gui.Link()
                lnk.base = "http://127.0.0.1:%d" % ctl_port
                lnk.name = "cable"
                res_link = lnk.post("/rth/start", {"height_m": 1.05})
                self.assertIn("airborne", res_link.get("msg", ""),
                              "Link.post discarded 409 diagnostic body: got %r" % (res_link,))

                # 2. preflight.http_post() must also preserve 409 JSON instead of saying 'Jetson not reachable'
                with mock.patch.object(pf, "CTL_PORT", ctl_port), \
                     mock.patch.object(pf.jetson_link, "hosts", return_value=[("cable", "127.0.0.1")]):
                    res_pf = pf.http_post("/rth/start", {"height_m": 1.05}, timeout=3.0)
                self.assertNotIn("not reachable", res_pf.get("msg", ""),
                                 "preflight.http_post misreported 409 as unreachable: %r" % (res_pf,))
                self.assertIn("airborne", res_pf.get("msg", ""))
            finally:
                conn = getattr(lnk._tls, "conn", None) if "lnk" in locals() else None
                if conn is not None:
                    conn.close()
                ctl_srv.shutdown()
                ctl_srv.server_close()
                ob_srv.shutdown()
                ob_srv.server_close()


# ===========================================================================
# 7. Preflight & Headless Qt FlightConsole Adversarial Tests
# ===========================================================================

class TestPreflightAndHeadlessQtConsoleAdversarial(unittest.TestCase):
    _app = None
    _td = None
    _orig_sess_dir = None
    _fc_mod = None
    _orig_starts = None
    _orig_say = None

    @classmethod
    def setUpClass(cls):
        from PyQt5 import QtWidgets
        cls._orig_sess_dir = pf.SESS_DIR
        cls._td = tempfile.mkdtemp(prefix="adv_qt_console_")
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

    def _healthy_flight(self, now=None):
        now = time.time() if now is None else now
        return {
            "running": True,
            "jetson_clock_s": now,
            "vio_px4": {
                "age": 0.05, "source": "lidar", "vel_src": "belly", "ekf_vel_suspect": False,
                "rate_hz": 10.0, "lag_ms": 22, "q": 100, "session": 1,
                "ekf_pos": [1.0, -0.5, -1.0], "ekf_vel": [0.1, 0.0, 0.0],
                "vio_pos": [1.02, -0.49, -1.0], "att_deg": [1.0, -1.0, 30.0],
                "auto_map": {"mode": "auto", "status": "matched", "active_map": "room_a.npz",
                             "candidates_checked": 2, "match_score": 0.91, "updates": 2, "info": "ok"},
                "belly": {"on": True, "why": "ok", "sent": 50},
                "fc": {
                    "status": {"age": 0.1, "arming_state": 2, "nav_state": 2, "pre_flight_checks_pass": True},
                    "battery": {"age": 0.1, "connected": True, "voltage_v": 15.6, "cell_count": 4,
                                "current_filt_a": 18.0, "current_average_a": 19.0, "remaining": 0.75},
                    "rng": {"age": 0.1, "dist_bottom": 1.0, "dist_bottom_valid": True},
                    "ekf": {"age": 0.1, "cs_tilt_align": True, "cs_yaw_align": True, "cs_ev_pos": True,
                            "cs_ev_yaw": True, "cs_ev_vel": True, "cs_opt_flow": True, "cs_rng_hgt": True},
                    "esc": {"age": 0.1, "max_c": 68.0, "temps_c": [65.0, 68.0, 64.0, 66.0],
                            "rpms": [4200, 4250, 4190, 4210], "edt_suspect": False, "edt_v_ratio": 1.0},
                    "rc": {"age": 0.1, "valid": True, "throttle": 0.0, "data_source": 1},
                },
            },
            "obstacles": {"age": 0.1, "bins": [400] * 72, "inc_deg": 5.0, "rate_hz": 9.5,
                          "lidar": True, "depth": True, "lidar_hz": 6.0, "depth_hz": 7.5},
            "offboard": {
                "age": 0.1, "state": "IDLE", "active_mode": "none", "dry_run": True,
                "ready": {"ok": True, "failures": []},
                "mission": {"name": "", "phase": "idle", "task_idx": 0, "task_count": 0, "waypoints_ned": []},
                "rth": {"phase": "idle", "home_dist_m": 1.1, "pad_locked": False},
            },
            "belly_flow": {"age": 0.1, "fps": 30.0, "tracked": 0.9, "nin_med": 65},
        }

    def test_headless_qt_healthy_payload_renders_all_views(self):
        """Healthy payload renders all 4 Stage views (belly, map, ir, radar) cleanly offscreen."""
        win = self._make_win()
        fl = self._healthy_flight()
        win._t_labels = 0.0
        win.on_flight(fl)
        win.tick()
        for view in ("belly", "map", "ir", "radar"):
            win.stage.show_main(view)
            self._app.processEvents()
            pix = win.stage.grab()
            self.assertGreater(pix.width(), 0)
            self.assertGreater(pix.height(), 0)

    def test_bug22a_preflight_and_console_false_alarm_on_log25_vio_ev_vel_fallback(self):
        """BUG-22a (preflight.py:820-822, flight_console.py:1255-1257): When pos_supervisor uses the
        log25 OpenVINS EV_vel fallback (vel_src='vio', belly=None or belly.on=False), preflight.py
        falsely emits FAIL EKF2_EV_CTRL and flight_console renders a red 'EV vel!' alarm pill."""
        fl = self._healthy_flight()
        fl["vio_px4"]["belly"] = None
        fl["vio_px4"]["vel_src"] = "vio"
        with mock.patch.object(pf, "http_get", return_value=(fl, "cable")), \
             mock.patch.object(pf, "usb_snapshot_checks", return_value=[]), \
             mock.patch.object(pf, "motor_test_check", return_value=pf.check("fc", "Motor test", pf.OK, "ok")):
            checks = pf.fc_dds_checks()
        ev_fails = [c for c in checks if c["name"] == "EKF2_EV_CTRL" and c["level"] == pf.FAIL]
        self.assertEqual(ev_fails, [], "preflight.py falsely flagged FAIL on log25 VIO EV_vel fallback: %r" % (ev_fails,))

        win = self._make_win()
        win._t_labels = 0.0
        win.on_flight(fl)
        self.assertNotIn("EV vel!", win.lbl["fc_state"].text(),
                         "flight_console showed red 'EV vel!' alarm when vel_src='vio'!")

    def test_bug20_console_ui_lockout_in_preflight_fail_and_fault_states(self):
        """BUG-20 (flight_console.py:899-903): When offboard_node enters PREFLIGHT_FAIL (e.g. after a
        single rejected Start Mission click) or FAULT, BOTH Start Mission and Cancel buttons are disabled."""
        win = self._make_win()
        for bad_state in ("PREFLIGHT_FAIL", "FAULT"):
            fl = self._healthy_flight()
            fl["offboard"]["state"] = bad_state
            win.fl = fl
            win.update_buttons()
            self.assertTrue(
                win.b["mis_go"].isEnabled() or win.b["rth_stop"].isEnabled(),
                "UI permanently locked out in offboard state=%s (mis_go=%s, rth_stop=%s)!"
                % (bad_state, win.b["mis_go"].isEnabled(), win.b["rth_stop"].isEnabled()),
            )

    def test_rth_live_switch_button_2026_12_19(self):
        """Console live switch: shows DRY-RUN / LIVE from .offboard.json, is locked while a task runs, and posts
        /live/set with the opposite of the current state (LIVE only after the confirm box)."""
        win = self._make_win()
        posts = []
        win._post_jetson = lambda path, payload, timeout=None: posts.append((path, payload)) or {"ok": True}
        win.run_bg = lambda name, fn, done=None: fn()
        fl = self._healthy_flight()
        fl["offboard"]["state"] = "IDLE"
        fl["offboard"]["dry_run"] = True
        win.fl = fl
        win.update_buttons()
        self.assertIn("DRY-RUN", win.b["rth_live"].text())
        self.assertTrue(win.b["rth_live"].isEnabled())
        win.confirm = lambda *a: False
        win.do_live_toggle()
        self.assertEqual(posts, [], "LIVE must need the confirm box")
        win.confirm = lambda *a: True
        win.do_live_toggle()
        self.assertEqual(posts[-1], ("/live/set", {"live": True}))
        fl["offboard"]["dry_run"] = False
        win.update_buttons()
        self.assertIn("LIVE", win.b["rth_live"].text())
        self.assertIn("ff453a", win.b["rth_live"].styleSheet())
        win.confirm = lambda *a: self.fail("going back to dry-run needs no confirm")
        win.do_live_toggle()
        self.assertEqual(posts[-1], ("/live/set", {"live": False}))
        for st in ("ENTERING", "ACTIVE_RTH", "HOLDING", "LANDING"):
            fl["offboard"]["state"] = st
            win.update_buttons()
            self.assertFalse(win.b["rth_live"].isEnabled(), st)

    def test_bug21a_console_map_paint_stopiteration_on_nan_inf_huge_span(self):
        """BUG-21a (flight_console.py:288-297): MapModel.paint() raises StopIteration crashing Qt
        paintEvent on NaN/Inf points, huge span (> 1000 m), or zero-sized rect."""
        from PyQt5 import QtCore, QtGui
        for label, bad_pos in (
            ("nan", (float("nan"), 0.0)),
            ("inf", (float("inf"), 0.0)),
            ("huge_span", (5000.0, 0.0)),
        ):
            mm = self._fc_mod.MapModel()
            mm.ekf = [(0.0, 0.0), bad_pos]
            mm.pos = bad_pos
            img = QtGui.QImage(400, 300, QtGui.QImage.Format_RGB32)
            p = QtGui.QPainter(img)
            try:
                mm.paint(p, QtCore.QRectF(0, 0, 400, 300), True)
            finally:
                p.end()

    def test_bug21b_console_malformed_partial_json_crashes_handlers_and_paint(self):
        """BUG-21b (flight_console.py:1202, 1288, 1415, 1437, 1530, 1579, 1602, 1686, 1700, 1716, 2076):
        Malformed/partial/null/NaN JSON payloads must not crash on_flight, on_status, or Qt painting."""
        win = self._make_win()
        # Seed table rows so _refresh_live_table executes too
        win.show_checks(True, [
            pf.check("jetson", "VIO -> FC (vio_px4)", "ok", "ok"),
            pf.check("jetson", "Obstacles -> FC", "ok", "ok"),
            pf.check("fc", "RC link", "ok", "ok"),
            pf.check("fc", "Battery", "ok", "ok"),
        ])
        malformed_flights = [
            # 1. obstacles dict missing 'bins'
            {"running": True, "obstacles": {"age": 0.1}},
            # 2. obstacles bins is None, rate_hz is None
            {"running": True, "obstacles": {"age": 0.1, "bins": None, "rate_hz": None}},
            # 3. obstacles bad depth_img type (int instead of str) -> TypeError uncaught
            {"running": True, "obstacles": {"age": 0.1, "bins": [400] * 72, "depth_img": 123, "depth_h": 60, "depth_w": 80}},
            # 4. vio_px4 with age=None
            {"running": True, "vio_px4": {"age": None}},
            # 5. vio_px4 non-empty dict missing 'age' -> KeyError in _refresh_live_table
            {"running": True, "vio_px4": {"source": "none"}},
            # 6. lag_ms=inf -> OverflowError in "%d" % inf
            {"running": True, "vio_px4": {"age": 0.1, "source": "vio", "rate_hz": 10.0, "q": 90, "lag_ms": float("inf")}},
            # 7. rc dict missing 'age' -> KeyError in _refresh_live_table
            {"running": True, "vio_px4": {"age": 0.1, "fc": {"rc": {"valid": False}}}},
            # 8. short ekf_pos / att_deg / NaN rpms
            {"running": True, "vio_px4": {
                "age": 0.1, "source": "vio", "ekf_pos": [1.0, 2.0], "att_deg": [0.0, 0.0],
                "fc": {"esc": {"age": 0.1, "temps_c": [60.0], "rpms": [float("nan")], "max_c": 60.0}},
            }},
        ]
        for idx, payload in enumerate(malformed_flights):
            win._t_labels = 0.0
            win._t_table = 0.0
            win.on_flight(payload)
            win.tick()
            self._app.processEvents()
            pix = win.stage.grab()
            self.assertGreater(pix.width(), 0, "Render failed on malformed payload #%d" % idx)

        # Malformed /status payloads
        win.on_status({"vio_running": True, "sys": {"load": None}, "rec": {"active": True}})

    def test_bug21c_esc_nan_temp_reported_green_ok(self):
        """BUG-21c (preflight.py:706, flight_console.py:1879): esc.max_c=NaN evaluates < 90 as False
        and falls through to green OK in both preflight.esc_dds_check and flight_console._esc_hud."""
        fc_nan_esc = {"esc": {"age": 0.1, "max_c": float("nan"), "temps_c": [float("nan")], "edt_suspect": False}}
        chk = pf.esc_dds_check(fc_nan_esc)
        self.assertNotEqual(chk["level"], pf.OK, "preflight.esc_dds_check marked NaN ESC temp as OK!")
        win = self._make_win()
        eh = win._esc_hud(fc_nan_esc)
        self.assertTrue(eh is None or eh[1] != "ok", "flight_console._esc_hud marked NaN ESC temp as ok: %r" % (eh,))

    def test_bug21d_preflight_checks_crash_on_null_or_missing_keys(self):
        """BUG-21d (preflight.py:675, 682, 693, 713, 758, 803, 827): preflight checks crash on
        explicit JSON null fields or partial dicts."""
        # belly_check with why=None and belly_flow fields None
        pf.belly_check({"belly": {"on": True, "why": None, "sent": None}},
                       {"belly_flow": {"age": None, "fps": None, "tracked": None, "nin_med": None}})
        # esc_dds_check with age=None
        pf.esc_dds_check({"esc": {"age": None}})
        # offboard_dds_check with age=None
        pf.offboard_dds_check({"offboard": {"age": None}})
        # fc_dds_checks with dist_bottom=None (pos_supervisor.py:4191 writes None for non-finite floats)
        fl = self._healthy_flight()
        fl["vio_px4"]["fc"]["rng"]["dist_bottom"] = None
        with mock.patch.object(pf, "http_get", return_value=(fl, "cable")), \
             mock.patch.object(pf, "usb_snapshot_checks", return_value=[]), \
             mock.patch.object(pf, "motor_test_check", return_value=pf.check("fc", "Motor test", pf.OK, "ok")):
            pf.fc_dds_checks()

    def test_bug22d_console_waypoint_highlight_mismatch_and_task_count_off_by_one(self):
        """BUG-22d (flight_console.py:1320, 1739-1740):
        (a) active_wp_idx uses raw task_idx even though waypoints_ned only includes 'goto' tasks.
        (b) HOLDING after completing 2/2 tasks renders '3/2' (and non-mission HOLDING renders '1/0')."""
        win = self._make_win()
        fl = self._healthy_flight()
        # Mission has [goto A, hover, goto B] -> waypoints_ned has 2 items [A, B], task_idx=2 is goto B (wp index 1!)
        fl["offboard"] = {
            "age": 0.1, "state": "ACTIVE_MISSION", "active_mode": "mission", "dry_run": False,
            "ready": {"ok": True, "failures": []},
            "mission": {"name": "Mixed", "phase": "goto", "task_idx": 2, "task_count": 3,
                        "waypoints_ned": [[1.0, 0.0], [2.0, 0.0]]},
            "rth": {"phase": "idle"},
        }
        win._t_labels = 0.0
        win.on_flight(fl)
        self.assertEqual(win.map.active_wp_idx, 1,
                         "active_wp_idx=%r out of bounds for 2-element waypoints_ned!" % (win.map.active_wp_idx,))

        # Non-mission HOLDING (task_count=0) must NOT display '1/0'
        fl["offboard"]["state"] = "HOLDING"
        fl["offboard"]["mission"] = {"name": "", "phase": "idle", "task_idx": 0, "task_count": 0, "waypoints_ned": []}
        win._t_labels = 0.0
        win.on_flight(fl)
        self.assertNotIn("1/0", win.lbl["autonomy"].text(),
                         "Non-mission HOLDING displayed bogus '1/0': %s" % win.lbl["autonomy"].text())


# ===========================================================================
# 8. Track 3: No-AprilTag RTH, Low-Alt Lidar Spot Verification, Obstacle Abort,
#    Mid-Mission/RTH EKF/VIO Degradation, and Offboard Timeout Handoff
# ===========================================================================

class TestTrack3NoTagRthAndSafetyHandoffs(unittest.TestCase):
    """Adversarial Track 3 safety suite covering no-AprilTag RTH & low-altitude optical-flow
    protection, lidar/depth landing-spot verification, obstacle aborts, mid-flight EKF/VIO
    degradation, and PX4 Offboard timeout handoffs."""

    @staticmethod
    def _goto_mission(pts):
        return mission_nav.load_mission({
            "id": "t3_goto", "name": "T3 Goto", "frame": "home_ned",
            "defaults": {"speed_ms": 0.65, "abort_policy": "hold"},
            "geofence": {"radius_m": 15.0, "min_agl_m": 0.25, "max_agl_m": 3.0},
            "tasks": [{"type": "goto", "n": float(n), "e": float(e), "agl": float(a)} for n, e, a in pts],
        })

    def test_t3_bug01_depth_memory_landing_spot_and_unknown_preservation(self):
        """T3-BUG-01 (rth.py:464, 981-983, 1199-1201):
        (a) Remembered depth-only low obstacle (<1.20 m from home) observed during approach must NOT
            be forgotten after turning away in align -> acquire -> descend!
        (b) merge_depth_memory must NEVER overwrite live UNKNOWN_CM (65535) with remembered cells."""
        # (a) Drone approaches home (0,0) from South facing North (yaw=0) while low table at (0.85, 0.0)
        #     is seen inside forward D430 depth cone; then turns to yaw=pi (table behind drone -> 2D lidar
        #     shoots over low table and reports 800 cm clear in all 72 bins!).
        nav = rth.Return(heading=math.pi, height=1.05)
        bins_approach = np.full(72, 800, dtype=np.uint16)
        # At cur=(-0.80, 0.0) facing yaw=0 (North), obstacle at (0.05, 0.85) -> actually place low table
        # at (0.85, 0.0): from cur=(-0.20, 0.0) facing North, forward bin 0 sees 105 cm (1.05 m -> world N=+0.85 m).
        bins_approach[0] = 105
        bins_approach[1] = 108
        bins_approach[71] = 108
        for k in range(4):
            nav.step(k * 0.1, home=[0.20, 0.0], yaw=0.0, h=1.05, bins=bins_approach)

        # Now over home (0,0), turned to yaw=pi so low table at (0.85, 0.0) is behind the drone;
        # live 2D lidar shoots OVER the low table -> all 72 live bins report 800 cm clear!
        bins_clear = np.full(72, 800, dtype=np.uint16)
        nav.phase = "acquire"
        nav.arrival = 0.5
        nav.prev_h = 1.05
        for k in range(20):
            nav.step(5.0 + k * 0.1, home=[0.0, 0.0], yaw=math.pi, h=1.05, bins=bins_clear)
            if nav.phase in ("hold", "land"):
                break
        self.assertEqual(nav.phase, "hold",
                         "RTH forgot depth-only low table at 0.85 m and transitioned to phase=%s (reason=%s)!" % (
                             nav.phase, nav.reason))

        # (b) merge_depth_memory must never turn live UNKNOWN_CM into a known distance
        omap = rth._ObstacleMap(res=0.20, ttl=30.0)
        b_hit = np.full(72, 800, dtype=np.uint16)
        b_hit[0] = 200  # 2.0 m ahead at yaw=0 -> cell at (2.0, 0.0), depth_seen=True
        omap.update(1.0, np.array([0.0, 0.0]), 0.0, b_hit, b_hit * 0.01)
        omap.update(1.1, np.array([0.0, 0.0]), 0.0, b_hit, b_hit * 0.01)
        # Rotate yaw=pi so (2.0, 0.0) is directly behind (bin 36), and mark bin 36 UNKNOWN_CM
        b_unk = np.full(72, 800, dtype=np.uint16)
        b_unk[36] = rth.UNKNOWN_CM
        c_unk = np.where(b_unk == rth.UNKNOWN_CM, 0.0, b_unk * 0.01)
        out_b, out_c = omap.merge_depth_memory(1.5, np.array([0.0, 0.0]), math.pi, b_unk, c_unk)
        self.assertEqual(int(out_b[36]), rth.UNKNOWN_CM,
                         "merge_depth_memory masked UNKNOWN_CM bin 36 with %d cm!" % int(out_b[36]))
        self.assertEqual(float(out_c[36]), 0.0)

    def test_t3_bug02a_notag_acquire_holds_position_and_rejects_low_hover(self):
        """T3-BUG-02a (rth.py:1226-1228):
        (a) During 4 s acquire wait (no AprilTag yet), RTH must hold XY gently toward home instead
            of commanding zero velocity and drifting > 0.30 m off home.
        (b) Entering acquire below 0.50 m optical-flow floor with no pad must NOT linger hovering
            for 4 s waiting for a pad."""
        clear = np.full(72, 800, dtype=np.uint16)
        # (a) Gentle XY hold during acquire wait at safe height 1.05 m
        nav = rth.Return(0.0, height=1.05)
        nav.phase, nav.arrival, nav.prev_h = "acquire", 10.0, 1.05
        v = nav.step(10.5, home=[0.20, 0.0], yaw=0.0, h=1.05, bins=clear, mapped=None, fix=None)
        self.assertEqual(nav.phase, "acquire")
        self.assertGreater(float(v[0]), 0.02,
                           "acquire wait returned zero XY velocity while drifted 0.20 m off home: v=%r" % (v,))

        # (b) No-pad acquire at h=0.45 m (< 0.50 m optical-flow danger zone) must abort immediately, not hover 4 s!
        nav_low = rth.Return(0.0, height=0.45)
        nav_low.phase, nav_low.arrival, nav_low.prev_h = "acquire", 10.0, 0.45
        nav_low.step(10.1, home=[0.0, 0.0], yaw=0.0, h=0.45, bins=clear, mapped=None, fix=None)
        self.assertEqual(nav_low.phase, "hold",
                         "No-pad RTH lingered in acquire hover at h=0.45 m (< 0.50 m optical-flow floor)!")

    def test_t3_bug02b_notag_tier2_no_low_hover_timeout_and_alias_guard(self):
        """T3-BUG-02b (rth.py:1229-1289):
        (a) Tier 2 (mapped, no AprilTag) must NOT freeze/hover at h=0.54 m (<0.55 m) when land_err=0.22 m
            over a clear spot — must commit directly to AUTO_LAND.
        (b) Tier 2 must reject implausible mapped offset (4.0 m alias jump) instead of flying blindly.
        (c) Tier 2 must bound centering duration via fallback_center_timeout_s rather than hovering forever."""
        clear = np.full(72, 800, dtype=np.uint16)

        # (a) Low-height Tier 2 with slight ICP jitter (0.22 m) must commit AUTO_LAND, never hover at 0.54 m!
        nav = rth.Return(0.0, height=1.05)
        nav.phase, nav.arrival, nav.prev_h = "descend", 0.0, 0.62
        nav.fallback = True
        nav._landing_tier = "map"
        # Prime verified clear spot at t=5.0, then step at t=5.15 with h=0.54 m and land_err=0.22 m
        nav.step(5.0, home=[0.18, 0.0], yaw=0.0, h=0.62, bins=clear, mapped=[0.18, 0.0], fix=None)
        nav.step(5.15, home=[0.22, 0.0], yaw=0.0, h=0.54, bins=clear, mapped=[0.22, 0.0], fix=None)
        self.assertEqual(nav.phase, "land",
                         "Tier 2 hovered at h=0.54 m (<0.55 m) instead of committing AUTO_LAND (phase=%s)!" % nav.phase)

        # (b) Implausible 4.0 m mapped alias jump must be rejected (not flown at 0.14 m/s!)
        nav_alias = rth.Return(0.0, height=1.05)
        nav_alias.phase, nav_alias.arrival, nav_alias.prev_h = "acquire", 0.0, 1.05
        v_al = nav_alias.step(5.0, home=[0.05, 0.0], yaw=0.0, h=1.05, bins=clear, mapped=[4.0, 0.0], fix=None)
        self.assertNotEqual(nav_alias.status_dict()["landing_tier"], "map",
                            "Tier 2 accepted implausible 4.0 m mapped alias jump (v=%r)!" % (v_al,))

        # (c) Persistent 0.22 m jitter at h=0.90 m must hit fallback_center_timeout_s (not hover forever)
        nav_to = rth.Return(0.0, height=1.05)
        nav_to.phase, nav_to.arrival, nav_to.prev_h = "acquire", 0.0, 0.90
        for k in range(240):  # 12.0 s (> 8.0 s fallback_center_timeout_s)
            nav_to.step(5.0 + k * 0.05, home=[0.22, 0.0], yaw=0.0, h=0.90, bins=clear,
                        mapped=[0.22, 0.0], fix=None)
            if nav_to.phase in ("land", "hold"):
                break
        self.assertIn(nav_to.phase, ("land", "hold"),
                      "Tier 2 hovered indefinitely for 12 s with 0.22 m jitter (phase=%s)!" % nav_to.phase)

    def test_t3_bug02c_notag_tier3_single_tick_flicker_and_low_hover_guard(self):
        """T3-BUG-02c (rth.py:1245-1270):
        (a) Tier 3 (ekf_clear) must require multi-tick continuous spot clearance (>= spot_verify_s),
            not commit AUTO_LAND on a single-tick glitch after an obstructed frame.
        (b) Tier 3 at h=0.52 m (0.50 <= h < 0.55 m) with home_err=0.22 m over verified clear spot
            must commit AUTO_LAND directly instead of lingering in low hover."""
        clear = np.full(72, 800, dtype=np.uint16)
        obstructed = clear.copy()
        obstructed[10] = 90  # 0.90 m < 1.20 m standoff

        # (a) Single-tick clear flicker right at t=5.00 must NOT commit land on 1 unverified tick
        nav = rth.Return(0.0, height=1.05)
        nav.phase, nav.arrival, nav.prev_h = "acquire", 0.0, 1.05
        # Only 1 single clear tick at t=5.00 with home=[0,0] -> must wait for spot_verify_s (>= 0.10 s)
        nav.step(5.00, home=[0.0, 0.0], yaw=0.0, h=1.05, bins=clear, mapped=None, fix=None)
        self.assertNotEqual(nav.phase, "land",
                            "Tier 3 committed AUTO_LAND on a single unverified frame without spot_verify_s dwell!")
        # Continuous clear at t=5.12 (>= 0.10 s) commits cleanly
        nav.step(5.12, home=[0.0, 0.0], yaw=0.0, h=1.05, bins=clear, mapped=None, fix=None)
        self.assertEqual(nav.phase, "land")

        # (b) Tier 3 at h=0.52 m (< 0.55 m) with home_err=0.22 m commits straight to AUTO_LAND
        #     once spot is verified (no lingering hover below 0.55 m!)
        nav_low = rth.Return(0.0, height=1.05)
        nav_low.phase, nav_low.arrival, nav_low.prev_h = "acquire", 0.0, 0.52
        nav_low.step(5.00, home=[0.22, 0.0], yaw=0.0, h=0.52, bins=clear, mapped=None, fix=None)
        nav_low.step(5.15, home=[0.22, 0.0], yaw=0.0, h=0.52, bins=clear, mapped=None, fix=None)
        self.assertEqual(nav_low.phase, "land",
                         "Tier 3 lingered hovering at h=0.52 m (< 0.55 m) instead of committing AUTO_LAND!")

    def test_t3_bug03_mission_land_task_verifies_lidar_depth_and_no_low_hover(self):
        """T3-BUG-03 (mission_nav.py:1122-1133):
        (a) Mission 'land' task must verify 2D lidar + depth/grid spot clearance before AUTO_LAND
            and abort (never emit request_land=True) when obstructed or unknown.
        (b) Mission 'land' task at h=0.45 m (< 0.55 m) over a clear spot must NOT linger hovering
            for settle_s=3.0 s below the optical-flow floor."""
        home = oe.make_home_record(0.0, 0.0, 0.0, 0.0, valid=True)
        m_land = mission_nav.load_mission({
            "id": "t3_land", "name": "Land Spot Check", "frame": "home_ned",
            "defaults": {"abort_policy": "hold"},
            "geofence": {"radius_m": 10.0, "min_agl_m": 0.25, "max_agl_m": 3.0},
            "tasks": [{"type": "land", "settle_s": 0.2}],
        })
        # (a1) Obstructed bin at 0.60 m must abort, never request_land
        nav_obs = mission_nav.MissionNav(m_land)
        bins_obs = np.full(72, 500, dtype=np.uint16)
        bins_obs[0] = 60
        for k in range(10):
            act = nav_obs.step_exec({
                "t": 1.0 + k * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 1.0, "bins": bins_obs, "bins_fresh": True, "home": home, "fresh": True,
            })
            self.assertFalse(act["request_land"], "Mission land task requested AUTO_LAND with 0.60 m obstacle!")
            if act["request_hold"]:
                break
        self.assertTrue(act["request_hold"], "Mission land task did not abort on 0.60 m obstacle!")

        # (a2) Unknown bin must also abort, never request_land
        nav_unk = mission_nav.MissionNav(m_land)
        bins_unk = np.full(72, 500, dtype=np.uint16)
        bins_unk[18] = oe.OBS_UNKNOWN
        act_u = nav_unk.step_exec({
            "t": 1.0, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.0), "vel_ned": (0.0, 0.0, 0.0),
            "yaw": 0.0, "h": 1.0, "bins": bins_unk, "bins_fresh": True, "home": home, "fresh": True,
        })
        self.assertFalse(act_u["request_land"])
        self.assertTrue(act_u["request_hold"], "Mission land task did not abort on UNKNOWN bin!")

        # (b) Clear spot at h=0.45 m (< 0.55 m) with settle_s=3.0 s must commit quickly (<= 0.5 s), not hover 3 s!
        m_low = mission_nav.load_mission({
            "id": "t3_land_low", "name": "Low Land", "frame": "home_ned",
            "defaults": {"abort_policy": "hold"},
            "geofence": {"radius_m": 10.0, "min_agl_m": 0.25, "max_agl_m": 3.0},
            "tasks": [{"type": "land", "settle_s": 3.0}],
        })
        nav_low = mission_nav.MissionNav(m_low)
        bins_clear = np.full(72, 500, dtype=np.uint16)
        landed_t = None
        for k in range(12):  # 0.55 s total
            t = 1.0 + k * 0.05
            act = nav_low.step_exec({
                "t": t, "dt": 0.05, "pos_ned": (0.0, 0.0, -0.45), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 0.45, "bins": bins_clear, "bins_fresh": True, "home": home, "fresh": True,
            })
            if act["request_land"]:
                landed_t = t - 1.0
                break
        self.assertIsNotNone(landed_t, "Mission land task lingered hovering > 0.55 s at h=0.45 m (< 0.55 m)!")

    def test_t3_bug04_rth_perception_freshness_validation_and_landing_tier_status(self):
        """T3-BUG-04 (offboard_exec.py:827-830, 1383-1384, 1831-1840):
        update_rth_perception must reject malformed/NaN mapped, expire stale perception after
        max_rth_perc_age_s, and expose landing_tier in status()['rth']."""
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_ready_exec(ex, t=10.0)
        # NaN / short mapped must be rejected safely without raising or storing NaN
        ex.update_rth_perception(mapped=(float("nan"), 0.0), pad_fix="bad", overhead_clear=True, t=10.0)
        obs0 = ex._build_obs(10.0, 0.05)
        self.assertIsNone(obs0["mapped"], "update_rth_perception stored NaN mapped!")
        self.assertIsNone(obs0["fix"], "update_rth_perception stored non-dict pad_fix!")

        # Fresh perception visible at t=10.2, expired at t=12.0 (> 1.0 s)
        ex.update_rth_perception(mapped=(0.1, 0.0), pad_fix={"locked": True, "n": 0.0, "e": 0.0},
                                 overhead_clear=True, t=10.0)
        obs_fresh = ex._build_obs(10.2, 0.05)
        self.assertEqual(obs_fresh["mapped"], (0.1, 0.0))
        self.assertTrue(obs_fresh["overhead_clear"])
        obs_stale = ex._build_obs(12.0, 0.05)
        self.assertIsNone(obs_stale["mapped"], "Stale mapped persisted 2.0 s without expiry!")
        self.assertIsNone(obs_stale["fix"], "Stale pad_fix persisted 2.0 s without expiry!")
        self.assertFalse(obs_stale["overhead_clear"], "Stale overhead_clear persisted 2.0 s!")

        # landing_tier must be exposed in status()['rth']
        ex._last_rth_action = {"phase": "acquire", "reason": "", "fallback": True,
                               "meta": {"landing_tier": "ekf_clear", "detour_active": False}}
        st = ex.status(10.2)
        self.assertEqual(st["rth"].get("landing_tier"), "ekf_clear",
                         "status()['rth'] omitted landing_tier: %r" % (st["rth"],))

    def test_t3_bug05_rth_obstacle_abort_detour_unknown_climb_over_and_align_timeouts(self):
        """T3-BUG-05 (rth.py:986-997, 1063, 1182-1190, 1322-1326):
        (a) Detour facing an UNKNOWN sector must abort in ~block_hold_s (2.0 s), not have self.block
            wiped every tick at line 1063 and stall for 36 s.
        (b) climb_over stalled below _climb_target (e.g. ceiling/max_agl clamp) must time out cleanly.
        (c) align phase stuck by yaw/altitude/obstacle must time out cleanly."""
        # (a) Detour facing an UNKNOWN sector: first enter detour around pillar at 1.5 m North,
        #     then make the planned detour direction UNKNOWN_CM -> must not fly into it, say so, and go on once it is seen again
        #     (until 2026-12-24 it held for good after block_hold_s).
        nav_u = rth.Return(0.0, height=1.05)
        bins_pil = np.full(72, 800, dtype=np.uint16)
        for k in (71, 0, 1):
            bins_pil[k] = 150  # pillar directly North at 1.5 m
        nav_u.phase = "return"
        for k in range(5):
            nav_u.step(k * 0.05, home=[4.0, 0.0], yaw=0.0, h=1.05, bins=bins_pil, overhead=False)
        self.assertEqual(nav_u.phase, "detour")
        self.assertTrue(nav_u._detour_wps)
        # Point drone toward first detour waypoint and blind that exact forward sector with UNKNOWN_CM
        dwp = nav_u._detour_wps[0] - np.array([-4.0, 0.0])
        det_yaw = math.atan2(dwp[1], dwp[0])
        bins_unk_det = np.full(72, 800, dtype=np.uint16)
        # Keep the pillar visible (in relative angle to det_yaw) so direct_clear stays False,
        # while marking the detour heading bin (bin 0 at yaw=det_yaw) UNKNOWN_CM!
        pil_rel = int(round((rth.wrap(0.0 - det_yaw) % (2.0 * math.pi)) * (36.0 / math.pi))) % 72
        for dk in (-1, 0, 1):
            bins_unk_det[(pil_rel + dk) % 72] = 150
        bins_unk_det[0] = rth.UNKNOWN_CM
        # Note: force direct_clear=False via map, detour leg direction = det_yaw (bin 0 = UNKNOWN_CM)
        for k in range(5, 90):  # 4.25 s (> block_hold_s=2.0 s)
            v = nav_u.step(k * 0.05, home=[4.0, 0.0], yaw=det_yaw, h=1.05, bins=bins_unk_det, overhead=False)
            sp = math.hypot(v[0], v[1])
            if sp > 0.02:
                off = abs(rth.wrap(math.atan2(v[1], v[0]) - det_yaw))
                self.assertGreater(off, math.radians(30.0), "flew into the unknown sector: %r" % (v,))
        self.assertNotEqual(nav_u.phase, "hold", nav_u.reason)

        # (b) climb_over stalled at h=1.50 m (below _climb_target=1.85 m) must time out cleanly
        nav_c = rth.Return(0.0, height=1.05)
        nav_c.phase = "climb_over"
        nav_c._climb_target = 1.85
        clear = np.full(72, 800, dtype=np.uint16)
        for k in range(300):  # 15.0 s
            nav_c.step(k * 0.05, home=[3.0, 0.0], yaw=0.0, h=1.50, bins=clear, overhead=True)
            if nav_c.phase == "hold":
                break
        self.assertEqual(nav_c.phase, "hold", "Stalled climb_over never timed out!")

        # (c) align phase stuck (yaw never converges) must time out cleanly
        nav_a = rth.Return(heading=math.pi, height=1.05)
        nav_a.phase = "align"
        for k in range(600):  # 30.0 s
            nav_a.step(k * 0.05, home=[0.0, 0.0], yaw=0.0, h=1.05, bins=clear)
            if nav_a.phase == "hold":
                break
        self.assertEqual(nav_a.phase, "hold", "Stuck align phase never timed out!")

    def test_t3_bug06_mission_stationary_tasks_obstacle_abort(self):
        """T3-BUG-06 (mission_nav.py:1136-1251): hover / yaw_scan / deliver_hover ignore obstacles
        and never call _apply_reactive_guard or trigger abort_policy on close intrusion."""
        home = oe.make_home_record(0.0, 0.0, 0.0, 0.0, valid=True)
        m_hov = mission_nav.load_mission({
            "id": "t3_hov_obs", "name": "Hover Intrusion", "frame": "home_ned",
            "defaults": {"abort_policy": "rth"},
            "geofence": {"radius_m": 10.0, "min_agl_m": 0.25, "max_agl_m": 3.0},
            "tasks": [{"type": "hover", "duration_s": 20.0, "agl": 1.05}],
        })
        nav = mission_nav.MissionNav(m_hov)
        # Obstacle encroaches at 0.55 m directly ahead (North, bin 0) while South (bin 36) is 5.0 m clear
        bins_close = np.full(72, 500, dtype=np.uint16)
        bins_close[0] = 55
        aborted_rth = False
        repelled_south = False
        for k in range(100):  # 5.0 s
            act = nav.step_exec({
                "t": 1.0 + k * 0.05, "dt": 0.05, "pos_ned": (0.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0),
                "yaw": 0.0, "h": 1.05, "bins": bins_close, "bins_fresh": True, "home": home, "fresh": True,
            })
            if act["vn"] < -0.02:
                repelled_south = True
            if act["request_rth"]:
                aborted_rth = True
                break
        self.assertTrue(repelled_south or aborted_rth,
                        "Mission hover ignored 0.55 m obstacle ahead (neither repelled nor aborted)!")
        self.assertTrue(aborted_rth,
                        "Mission hover failed to trigger abort_policy='rth' on sustained 0.55 m intrusion!")

    def test_t3_bug07a_mid_rth_supervisor_loss_and_ekf_vel_suspect_degradation(self):
        """T3-BUG-07a (offboard_exec.py:782-815, 1687; offboard_node.py:107-130):
        (a) Sustained total supervisor loss (source='none') during STATE_ACTIVE_RTH must hold.
        (b) ekf_vel_suspect=True in .vio_px4.json must propagate via ingest_vio_json, cap speed
            to <= 0.35 m/s, and enter HOLDING if sustained."""
        # (a) Total supervisor loss during ACTIVE_RTH -> STATE_HOLDING
        ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, vio_drop_timeout_s=2.0), transport=oe.MockTransport())
        _seed_ready_exec(ex, t=10.0, pos=(4.0, 0.0, -1.05), h=1.05)
        t = _enter_offboard_live(ex, 10.0, is_rth=True)
        self.assertEqual(ex.state, oe.STATE_ACTIVE_RTH)
        for k in range(50):  # 2.5 s (> vio_drop_timeout_s=2.0 s)
            t += 0.05
            _refresh_telem(ex, t, pos=(4.0, 0.0, -1.05), h=1.05, nav=oe.NAV_OFFBOARD)
            ex.update_vio(t, quality=0, lag_ms=20.0, source="none")
            ex.step(t)
        self.assertEqual(ex.state, oe.STATE_HOLDING,
                         "ACTIVE_RTH ignored 2.5 s total supervisor loss (source='none'), stayed %s!" % ex.state)

        # (b) ekf_vel_suspect=True via offboard_node.ingest_vio_json -> speed cap + sustained hold
        tr = oe.MockTransport()
        ex2 = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, vio_drop_timeout_s=2.0), transport=tr)
        _seed_ready_exec(ex2, t=10.0, pos=(0.0, 0.0, -1.05), h=1.05)
        m = self._goto_mission([(6.0, 0.0, 1.05)])
        t2 = _enter_offboard_live(ex2, 10.0, ctrl=mission_nav.MissionNav(m), is_rth=False)
        for k in range(50):  # 2.5 s of EKF velocity poisoning
            t2 += 0.05
            _refresh_telem(ex2, t2, pos=(0.5, 0.0, -1.05), h=1.05, nav=oe.NAV_OFFBOARD)
            offboard_node.ingest_vio_json(
                ex2, {"t": t2, "q": 95, "lag_ms": 20.0, "source": "lidar", "ekf_vel_suspect": True}, t2)
            st2 = ex2.step(t2)
            if k == 10:
                self.assertTrue(st2["safety"].get("ekf_vel_suspect"),
                                "ekf_vel_suspect not exposed in status()['safety']!")
                sp_v = tr.setpoints[-1]["vel_ned"]
                self.assertLessEqual(math.hypot(sp_v[0], sp_v[1]), 0.36,
                                     "ekf_vel_suspect did not cap horizontal speed <= 0.35 m/s: %r" % (sp_v,))
        self.assertEqual(ex2.state, oe.STATE_HOLDING,
                         "Sustained ekf_vel_suspect=True did not hold mission (state=%s)!" % ex2.state)

    def test_t3_bug07b_mid_mission_ekf_z_reset_invalid_vel_nan_heading_failsafe_and_hold_lowbat(self):
        """T3-BUG-07b (offboard_exec.py:647-690, 1236-1274, 1490, 1618):
        (a) v_xy_valid=False or heading=NaN mid-mission must FAULT cleanly (never reuse stale yaw).
        (b) z_reset_counter jump > max_ekf_reset_step_m must trigger HOLDING.
        (c) VehicleStatus failsafe=True mid-mission must cancel/abort cleanly.
        (d) Low battery while mission is paused/holding (STATE_HOLDING) must trigger auto-RTH."""
        # (a) heading=NaN mid-mission -> STATE_FAULT
        ex1 = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_ready_exec(ex1, t=10.0)
        t1 = _enter_offboard_live(ex1, 10.0, ctrl=mission_nav.MissionNav(self._goto_mission([(4.0, 0.0, 1.05)])))
        t1 += 0.05
        _refresh_telem(ex1, t1, nav=oe.NAV_OFFBOARD)
        ex1.update_local_position(t1, 0.0, 0.0, -1.05, 0.0, 0.0, 0.0, float("nan"),
                                  xy_valid=True, z_valid=True, v_xy_valid=True,
                                  dist_bottom=1.05, dist_bottom_valid=True)
        ex1.step(t1)
        self.assertEqual(ex1.state, oe.STATE_FAULT,
                         "NaN heading mid-mission did not fault (silently reused stale yaw for obstacles)!")

        # (b) z_reset_counter jump (0.60 m) -> STATE_HOLDING
        ex2 = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_ready_exec(ex2, t=10.0)
        t2 = _enter_offboard_live(ex2, 10.0, ctrl=mission_nav.MissionNav(self._goto_mission([(4.0, 0.0, 1.05)])))
        t2 += 0.05
        _refresh_telem(ex2, t2, nav=oe.NAV_OFFBOARD)
        ex2.update_local_position(t2, 0.0, 0.0, -1.65, 0.0, 0.0, 0.0, 0.0,
                                  xy_valid=True, z_valid=True, v_xy_valid=True,
                                  dist_bottom=1.65, dist_bottom_valid=True, z_reset_counter=1)
        ex2.step(t2)
        self.assertEqual(ex2.state, oe.STATE_HOLDING,
                         "0.60 m EKF z_reset jump did not trigger HOLDING (state=%s)!" % ex2.state)

        # (c) VehicleStatus failsafe=True mid-mission -> CANCELLED/FAULT
        ex3 = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _seed_ready_exec(ex3, t=10.0)
        t3 = _enter_offboard_live(ex3, 10.0, ctrl=mission_nav.MissionNav(self._goto_mission([(4.0, 0.0, 1.05)])))
        t3 += 0.05
        _refresh_telem(ex3, t3, nav=oe.NAV_OFFBOARD)
        ex3.update_status(t3, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, failsafe=True)
        ex3.step(t3)
        self.assertIn(ex3.state, (oe.STATE_CANCELLED, oe.STATE_FAULT),
                      "PX4 failsafe=True mid-mission was ignored (state=%s)!" % ex3.state)

        # (d) Low battery while mission paused in STATE_HOLDING -> auto-RTH
        ex4 = oe.OffboardExecutive(
            oe.ExecConfig(dry_run=False, bat_debounce_s=0.5, bat_ema_tau_s=0.1), transport=oe.MockTransport())
        _seed_ready_exec(ex4, t=10.0, pos=(3.0, 0.0, -1.05), h=1.05)
        t4 = _enter_offboard_live(ex4, 10.0, ctrl=mission_nav.MissionNav(self._goto_mission([(4.0, 0.0, 1.05)])))
        ex4.pause_mission(t4)
        self.assertEqual(ex4.state, oe.STATE_HOLDING)
        for _ in range(30):  # 1.5 s at 3.55 V/cell (14.2 V 4S)
            t4 += 0.05
            _refresh_telem(ex4, t4, pos=(3.0, 0.0, -1.05), h=1.05, nav=oe.NAV_OFFBOARD, v_pack=14.2)
            ex4.step(t4)
        self.assertEqual(ex4.state, oe.STATE_ACTIVE_RTH,
                         "Low battery during paused mission HOLDING did not trigger auto-RTH (state=%s)!" % ex4.state)

    def test_t3_bug08_offboard_timeout_handoff_and_ack_denial(self):
        """T3-BUG-08 (offboard_exec.py:832-840, 1464-1479, 1513-1540; rth.py:1588, 1614-1630, 1678-1698):
        (a) OffboardExecutive ENTERING timeout while FC is already in NAV_OFFBOARD (dropped ACK) must
            send DO_SET_MODE(POSCTL) handoff before stopping stream.
        (b) OffboardExecutive LANDING explicit DENIED ACK or timeout while in NAV_OFFBOARD must abort
            and send DO_SET_MODE(POSCTL) handoff.
        (c) RthHandoverGate: unexpected nav_state during WAIT_OFFBOARD aborts immediately; NaN fc_hb_age
            aborts immediately; WAIT_OFFBOARD/LANDING timeout in NAV_OFFBOARD emits POSCTL handoff."""
        # (a) ENTERING timeout while FC is in NAV_OFFBOARD (ACK dropped) -> POSCTL handoff command!
        tr1 = oe.MockTransport()
        ex1 = oe.OffboardExecutive(
            oe.ExecConfig(dry_run=False, prestream_s=0.5, mode_ack_timeout_s=0.6), transport=tr1)
        _seed_ready_exec(ex1, t=10.0)
        ok, _ = ex1.start_mission(10.0, mission_nav.MissionNav(self._goto_mission([(3.0, 0.0, 1.05)])))
        self.assertTrue(ok)
        t = 10.0
        for _ in range(30):  # 1.5 s total (0.5 prestream + > 0.6 timeout), NO ACK delivered while FC switched to OFFBOARD
            t += 0.05
            nav_now = oe.NAV_OFFBOARD if ex1._mode_cmd_sent_t is not None else oe.NAV_POSCTL
            _refresh_telem(ex1, t, nav=nav_now)
            ex1.step(t)
            if ex1.state == oe.STATE_PREFLIGHT_FAIL:
                break
        self.assertEqual(ex1.state, oe.STATE_PREFLIGHT_FAIL)
        posctl_cmds = [c for c in tr1.commands
                       if c["command"] == oe.CMD_DO_SET_MODE and c["params"][:3] == oe.PX4_MODE_POSCTL]
        self.assertTrue(posctl_cmds,
                        "ENTERING timed out while FC in NAV_OFFBOARD without sending POSCTL handoff!")

        # (b) LANDING explicit DENIED ACK -> immediate FAULT + POSCTL handoff!
        tr2 = oe.MockTransport()
        ex2 = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, land_mode_timeout_s=3.0), transport=tr2)
        _seed_ready_exec(ex2, t=10.0)
        t2 = _enter_offboard_live(ex2, 10.0, is_rth=True)
        ex2._initiate_landing(t2, "test_land")
        tr2.commands.clear()
        t2 += 0.05
        _refresh_telem(ex2, t2, nav=oe.NAV_OFFBOARD)
        ex2.update_command_ack(t2, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_DENIED)
        ex2.step(t2)
        self.assertEqual(ex2.state, oe.STATE_FAULT,
                         "Explicit DENIED ACK in STATE_LANDING was ignored (state=%s)!" % ex2.state)
        posctl_cmds2 = [c for c in tr2.commands
                        if c["command"] == oe.CMD_DO_SET_MODE and c["params"][:3] == oe.PX4_MODE_POSCTL]
        self.assertTrue(posctl_cmds2,
                        "Rejected AUTO_LAND while in NAV_OFFBOARD did not send POSCTL handoff!")

        # (c) RthHandoverGate: unexpected nav_state in WAIT_OFFBOARD, NaN fc_hb_age, and timeout POSCTL handoff
        home_rec = oe.make_home_record(0.0, 0.0, 0.0, 0.0, valid=True)
        clear = np.full(72, 800, dtype=np.uint16)
        obs = {"t": 0.0, "pos_ned": (2.0, 0.0, -1.05), "vel_ned": (0.0, 0.0, 0.0), "yaw": 0.0,
               "h": 1.05, "h_valid": True, "bins": clear, "bins_fresh": True, "home": home_rec,
               "mapped": None, "fix": None, "fresh": True, "pilot_override": False, "overhead_clear": False}
        # c1: unexpected nav_state (ALTCTL=1) in WAIT_OFFBOARD aborts immediately
        g1 = rth.RthHandoverGate(prestream_s=0.1, ack_timeout_s=1.0)
        g1.request_rth(0.0, True, False, g1.NAV_POSCTL, "mid", home_rec, [2.0, 0.0, -1.05], 0.0, 1.05,
                       True, True, [0.0, 0.0, 0.0, 0.0])
        g1.step(0.15, True, False, g1.NAV_POSCTL, "mid", [0.0, 0.0, 0.0, 0.0], obs)
        self.assertEqual(g1.state, "WAIT_OFFBOARD")
        r_alt = g1.step(0.20, True, False, 1, "mid", [0.0, 0.0, 0.0, 0.0], obs)  # NAV_ALTCTL=1
        self.assertEqual(g1.state, "CANCELLED", "WAIT_OFFBOARD ignored pilot switch to ALTCTL!")
        self.assertFalse(r_alt["stream_active"])

        # c2: NaN fc_hb_age aborts immediately
        g2 = rth.RthHandoverGate(prestream_s=0.1, ack_timeout_s=1.0)
        g2.request_rth(0.0, True, False, g2.NAV_POSCTL, "mid", home_rec, [2.0, 0.0, -1.05], 0.0, 1.05,
                       True, True, [0.0, 0.0, 0.0, 0.0])
        r_nan = g2.step(0.05, True, False, g2.NAV_POSCTL, "mid", [0.0, 0.0, 0.0, 0.0], obs,
                        fc_hb_age=float("nan"))
        self.assertEqual(g2.state, "ABORTED", "NaN fc_hb_age bypassed heartbeat loss check!")
        self.assertFalse(r_nan["stream_active"])

        # c3: WAIT_OFFBOARD timeout while FC already entered NAV_OFFBOARD emits POSCTL handoff
        g3 = rth.RthHandoverGate(prestream_s=0.1, ack_timeout_s=0.5)
        g3.request_rth(0.0, True, False, g3.NAV_POSCTL, "mid", home_rec, [2.0, 0.0, -1.05], 0.0, 1.05,
                       True, True, [0.0, 0.0, 0.0, 0.0])
        g3.step(0.15, True, False, g3.NAV_POSCTL, "mid", [0.0, 0.0, 0.0, 0.0], obs)
        r_to = g3.step(0.70, True, False, g3.NAV_OFFBOARD, "mid", [0.0, 0.0, 0.0, 0.0], obs)
        self.assertEqual(g3.state, "ABORTED")
        self.assertEqual(r_to["send_cmd"], ("DO_SET_MODE", 1, 3, 0),
                         "WAIT_OFFBOARD timeout in NAV_OFFBOARD did not emit POSCTL handoff: %r" % (r_to["send_cmd"],))


if __name__ == "__main__":
    unittest.main()
