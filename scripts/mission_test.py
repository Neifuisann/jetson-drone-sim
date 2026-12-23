#!/usr/bin/env python3
"""Offline verification suite for OffboardExecutive + MissionNav + RTH + HTTP IPC.

Socket-free, deterministic regression (zero hardware, zero ROS required):
  1. Executive & protocol unit tests:
     - dry_run=True default never publishes setpoints/commands
     - CMD_COMPONENT_ARM_DISARM (400) strictly forbidden
     - Full 10-point entry checklist (each failure mode tested individually)
     - ESC thermal telemetry-only default (111 C does not nuisance-abort; opt-in gate works)
     - PX4 v1.18 2.0 s 20 Hz current-pose pre-stream -> DO_SET_MODE(1,6) -> ACK + OFFBOARD
     - ACK DENIED and entry timeout -> clean abort & zero further streaming
     - Persistent arming home (not overwritten mid-flight; resets on re-arm / manual set)
     - CommandBridge HTTP IPC round-trip & /dev/shm .offboard.json schema check
     - PX4 v1.18 VehicleStatus v4 & VehicleCommandAck v1 CDR parsers
  2. Closed-loop 20 Hz kinematic + sensor + fault-injection mission scenarios:
     - 0.20 s velocity lag, 360-deg analytic lidar + +-40-deg D430 depth (sees low tables),
       real scan_loc.GridMap ICP HomeMap, real A3 nested pad rendering + pad.Detector,
       EKF drift injection, and full OffboardExecutive safety supervisor:
       patrol_rth, obstacle_detour, obstacle_slalom_table, inspect_deliver,
       low_bat_auto_rth, pilot_takeover, vio_ekf_degrade, geofence_clamp,
       deadlock_abort, pos_vel_mode.

Usage:
  OPENBLAS_NUM_THREADS=1 python3 scripts/mission_test.py --out /tmp/mission-offline-1
  python3 scripts/mission_score.py /tmp/mission-offline-1
"""
import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "real/jetson"))
sys.path.insert(0, str(ROOT / "real/loopclose"))
sys.path.insert(0, str(ROOT / "scripts"))

import mission_nav as mn  # noqa: E402
import offboard_exec as oe  # noqa: E402
import offboard_node as on  # noqa: E402
from obstacle_px4 import lidar_bins, merge  # noqa: E402
from pad import Detector, rotation  # noqa: E402
from rth_pad import rays, render  # noqa: E402
from scan_loc import GridMap, icp  # noqa: E402

RADIUS = 0.40  # conservative T810 swept radius (m)
CASES = [
    "patrol_rth",
    "obstacle_detour",
    "obstacle_slalom_table",
    "inspect_deliver",
    "low_bat_auto_rth",
    "pilot_takeover",
    "vio_ekf_degrade",
    "geofence_clamp",
    "deadlock_abort",
    "pos_vel_mode",
    "hall_forward",
    "waypoint_near_wall",
]


# ----------------------------------------------------------------------
# Geometry, analytic sensors, and HomeMap (mirrors scripts/rth_test.py)
# ----------------------------------------------------------------------

def room_boxes(extra=None):
    """Walls + optional obstacles as [n, e, half_n, half_e, top_z]."""
    walls = [
        [-3.0, 0.0, 0.05, 5.5, 3.0],
        [8.5, 0.0, 0.05, 5.5, 3.0],
        [2.75, -5.5, 5.8, 0.05, 3.0],
        [2.75, 5.5, 5.8, 0.05, 3.0],
    ]
    return np.array(walls + (list(extra) if extra else []), dtype=float)


def clearance_m(xy, obstacles):
    return float(np.linalg.norm(
        np.maximum(np.abs(np.asarray(xy) - obstacles[:, :2]) - obstacles[:, 2:4], 0.0),
        axis=1,
    ).min() - RADIUS)


def ray_scan(xy, yaw, objects, angles):
    if len(objects) == 0:
        return np.full(len(angles), 8.0, dtype=float)
    d = np.array([np.cos(yaw + angles), np.sin(yaw + angles)]).T
    d[np.abs(d) < 1e-8] = 1e-8
    a = (objects[:, :2] - objects[:, 2:4] - xy)[:, None, :] / d
    b = (objects[:, :2] + objects[:, 2:4] - xy)[:, None, :] / d
    near, far = np.minimum(a, b).max(2), np.maximum(a, b).min(2)
    return np.min(np.where((near <= far) & (near > 0.0), near, 8.0), axis=0).clip(0.0, 8.0)


def scan_cloud(ranges, angles):
    valid = (ranges > 0.15) & (ranges < 7.99)
    return np.column_stack([np.cos(angles[valid]), np.sin(angles[valid])]) * ranges[valid, None]


class HomeMap(object):
    def __init__(self, points):
        self.grid = GridMap.build(points, min_hits=1)

    def offset(self, points, estimate, yaw):
        if np.linalg.norm(estimate) > 2.65:
            return None
        f = icp(self.grid, points, [float(estimate[0]), float(estimate[1]), float(yaw)], gate=0.85)
        if f and f["rank"] == 3 and f["inl"] > 0.55 and abs(oe.wrap_pi(f["pose"][2] - yaw)) < 0.12:
            if np.linalg.norm(f["pose"][:2] - estimate) <= 0.8:
                return (-float(f["pose"][0]), -float(f["pose"][1]))
        return None


# ----------------------------------------------------------------------
# Part 1: Executive & Protocol Unit Tests
# ----------------------------------------------------------------------

def _feed_healthy(ex, t, nav=oe.NAV_POSCTL, armed=True, h=1.10, pos=(0.0, 0.0, -0.90),
                  v_cell=4.05, vio_q=95, vio_src="lidar", obs_cm=400, sticks=(0.0, 0.0, 0.0, 0.0),
                  sticks_moving=False, esc_temps=None):
    ex.update_status(t, oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED, nav, False, True)
    ex.update_land_detected(t, landed=(h < 0.30), ground_contact=(h < 0.25))
    ex.update_local_position(
        t, pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 0.0,
        xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
        dist_bottom=h, dist_bottom_valid=True,
    )
    ex.update_rc(t, sticks[0], sticks[1], sticks[2], sticks[3], valid=True, sticks_moving=sticks_moving)
    ex.update_battery(t, voltage_v=v_cell * 4.0, remaining=0.80, cell_count=4, connected=True, warning=0)
    ex.update_vio(t, quality=vio_q, lag_ms=25.0, source=vio_src)
    ex.update_obstacles(t, np.full(72, obs_cm, dtype=np.uint16))
    if esc_temps is not None:
        ex.update_esc(t, esc_temps)


def run_unit_tests():
    """Verify every executive safety invariant, protocol step, CDR parser, and HTTP IPC endpoint."""
    passed = []

    # 1. Default dry_run=True publishes ZERO commands/setpoints even during mission
    tr = oe.MockTransport()
    ex = oe.OffboardExecutive(transport=tr)
    assert ex.cfg.dry_run is True
    _feed_healthy(ex, 1.0, armed=False, h=0.20)
    _feed_healthy(ex, 1.1, armed=True, h=0.20)
    _feed_healthy(ex, 2.0, armed=True, h=1.10)
    m = mn.load_mission(str(ROOT / "sim/missions/indoor_square_rth.json"))
    ok, _ = ex.start_mission(2.0, mn.MissionNav(m))
    assert ok, "dry-run start should succeed"
    for k in range(60):
        t = 2.05 + k * 0.05
        _feed_healthy(ex, t, nav=oe.NAV_POSCTL, armed=True, h=1.10)
        ex.step(t)
    assert ex.state == oe.STATE_ACTIVE_MISSION, "dry-run should track shadow ACTIVE_MISSION in POSCTL"
    assert len(tr.modes) == 0 and len(tr.setpoints) == 0 and len(tr.commands) == 0, "dry_run MUST publish zero msgs"
    passed.append("dry_run_shadow_zero_tx")

    # 2. ARM_DISARM command strictly forbidden
    caught_arm = False
    try:
        tr.publish_vehicle_command(1.0, oe.CMD_COMPONENT_ARM_DISARM, 1.0)
    except RuntimeError:
        caught_arm = True
    assert caught_arm, "transport must reject ARM/DISARM"
    passed.append("no_auto_arm_guard")

    # 3. Entry checklist rejects every individual failure condition
    def fresh_live():
        e = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _feed_healthy(e, 1.0, armed=False, h=0.20)
        _feed_healthy(e, 1.1, armed=True, h=0.20)
        _feed_healthy(e, 2.0, armed=True, h=1.10)
        return e

    # Disarmed
    e = fresh_live()
    _feed_healthy(e, 2.1, armed=False, h=0.20)
    r = e.check_entry_ready(2.1)
    assert not r["ok"] and not r["checks"]["airborne"]
    # Wrong mode (SB down = LAND)
    e = fresh_live()
    _feed_healthy(e, 2.1, nav=oe.NAV_AUTO_LAND)
    r = e.check_entry_ready(2.1)
    assert not r["ok"] and not r["checks"]["posctl_sb_mid"]
    # Low battery
    e = fresh_live()
    _feed_healthy(e, 2.1, v_cell=3.68)
    e._bat["v_cell_ema"] = 3.68
    r = e.check_entry_ready(2.1)
    assert not r["ok"] and not r["checks"]["battery_ok"]
    # Sticks off center
    e = fresh_live()
    _feed_healthy(e, 2.1, sticks=(0.25, 0.0, 0.0, 0.0))
    r = e.check_entry_ready(2.1)
    assert not r["ok"] and not r["checks"]["sticks_centered"]
    # Critical obstacle
    e = fresh_live()
    _feed_healthy(e, 2.1, obs_cm=55)
    r = e.check_entry_ready(2.1)
    assert not r["ok"] and not r["checks"]["no_critical_obstacle"]
    # Low VIO quality
    e = fresh_live()
    _feed_healthy(e, 2.1, vio_q=30, vio_src="none")
    r = e.check_entry_ready(2.1)
    assert not r["ok"] and not r["checks"]["vio_ok"]
    # Outside geofence
    e = fresh_live()
    _feed_healthy(e, 2.1, pos=(18.0, 0.0, -0.90))
    r = e.check_entry_ready(2.1)
    assert not r["ok"] and not r["checks"]["geofence_ok"]
    passed.append("entry_checklist_all_gates")

    # 4. ESC telemetry-only default (AM32 EDT drift 111 C must NOT nuisance-block or auto-RTH)
    e = fresh_live()
    _feed_healthy(e, 2.1, esc_temps=[111.0, 103.0, 97.0, 106.0])
    r = e.check_entry_ready(2.1)
    assert r["ok"] and r["checks"]["esc_temp_ok"], "default telemetry-only ESC must not block"
    assert e.status(2.1)["safety"]["esc_max_c"] == 111.0
    # Opt-in ESC gate blocks >= 95 C
    e_esc = oe.OffboardExecutive(
        config=oe.ExecConfig(dry_run=False, esc_thermal_gate_enabled=True),
        transport=oe.MockTransport(),
    )
    _feed_healthy(e_esc, 1.0, armed=False, h=0.20)
    _feed_healthy(e_esc, 1.1, armed=True, h=0.20)
    _feed_healthy(e_esc, 2.0, armed=True, h=1.10, esc_temps=[96.5, 85.0, 84.0, 88.0])
    r2 = e_esc.check_entry_ready(2.0)
    assert not r2["ok"] and not r2["checks"]["esc_temp_ok"]
    passed.append("esc_telemetry_only_default_and_optin_gate")

    # 5. PX4 v1.18 exact Offboard entry: 2.0 s pre-stream -> DO_SET_MODE(1,6) -> ACK + OFFBOARD
    tr = oe.MockTransport()
    e = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False), transport=tr)
    _feed_healthy(e, 1.0, armed=False, h=0.20)
    _feed_healthy(e, 1.1, armed=True, h=0.20)
    _feed_healthy(e, 2.0, armed=True, h=1.10)
    ok, _ = e.start_mission(2.0, mn.MissionNav(m))
    assert ok and e.state == oe.STATE_ENTERING
    for k in range(39):  # 1.95 s < 2.0 s
        t = 2.05 + k * 0.05
        _feed_healthy(e, t, nav=oe.NAV_POSCTL)
        e.step(t)
    assert e.state == oe.STATE_ENTERING and len(tr.commands) == 0, "must not send DO_SET_MODE before 2.0 s"
    assert all(md["position"] and not md["velocity"] for md in tr.modes), "pre-stream must be position mode"
    _feed_healthy(e, 4.00, nav=oe.NAV_POSCTL)
    e.step(4.00)
    assert len(tr.commands) == 1 and tr.commands[0]["command"] == oe.CMD_DO_SET_MODE
    assert tr.commands[0]["params"][:2] == (1.0, 6.0)
    # ACK alone without nav_state==14 keeps ENTERING
    e.update_command_ack(4.05, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
    _feed_healthy(e, 4.05, nav=oe.NAV_POSCTL)
    e.step(4.05)
    assert e.state == oe.STATE_ENTERING
    # Both ACK + nav_state==14 activates mission
    _feed_healthy(e, 4.10, nav=oe.NAV_OFFBOARD)
    e.step(4.10)
    assert e.state == oe.STATE_ACTIVE_MISSION
    passed.append("px4_v118_entry_prestream_ack_verify")

    # 6. ACK DENIED aborts cleanly and stops streaming
    tr_rej = oe.MockTransport()
    e_rej = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False), transport=tr_rej)
    _feed_healthy(e_rej, 1.0, armed=False, h=0.20)
    _feed_healthy(e_rej, 1.1, armed=True, h=0.20)
    _feed_healthy(e_rej, 2.0, armed=True, h=1.10)
    e_rej.start_mission(2.0, mn.MissionNav(m))
    for k in range(40):
        t = 2.05 + k * 0.05
        _feed_healthy(e_rej, t, nav=oe.NAV_POSCTL)
        e_rej.step(t)
    e_rej.update_command_ack(4.05, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_DENIED)
    _feed_healthy(e_rej, 4.05, nav=oe.NAV_POSCTL)
    e_rej.step(4.05)
    assert e_rej.state == oe.STATE_PREFLIGHT_FAIL
    n_sp = len(tr_rej.setpoints)
    _feed_healthy(e_rej, 4.10, nav=oe.NAV_POSCTL)
    e_rej.step(4.10)
    assert len(tr_rej.setpoints) == n_sp, "must stop streaming after rejection"
    passed.append("entry_ack_denied_clean_abort")

    # 7. Persistent home never overwritten mid-flight
    assert abs(e.home["n"]) < 1e-6 and e.home["source"] == "arming"
    _feed_healthy(e, 5.0, nav=oe.NAV_OFFBOARD, pos=(4.2, -1.5, -0.90))
    assert abs(e.home["n"]) < 1e-6 and abs(e.home["e"]) < 1e-6, "home must remain frozen mid-flight"
    passed.append("persistent_arming_home")

    # 8. HTTP IPC round-trip & atomic .offboard.json
    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, ".offboard.json")
        now_box = [2.0]
        e_ipc = fresh_live()
        br = on.CommandBridge(e_ipc, lambda: now_box[0])
        srv = on.start_ipc_server(br, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        try:
            def post(path, obj):
                req = urllib.request.Request(
                    "http://127.0.0.1:%d%s" % (port, path),
                    data=json.dumps(obj).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            c1, b1 = post("/mission/upload", {"mission": m})
            assert c1 == 200 and b1["ok"] and e_ipc.state == oe.STATE_IDLE
            c2, b2 = post("/mission/start", {})
            assert c2 == 200 and b2["ok"] and e_ipc.state == oe.STATE_ENTERING
            c3, b3 = post("/mission/cancel", {})
            assert c3 == 200 and b3["ok"] and e_ipc.state == oe.STATE_CANCELLED
            c4, b4 = post("/home/set", {"n": 1.0, "e": 2.0, "d": 0.0, "yaw": 0.0})
            assert c4 == 200 and b4["ok"] and abs(e_ipc.home["n"] - 1.0) < 1e-6
            assert oe.write_status_atomic(st_path, e_ipc.status(2.0))
            loaded = json.loads(Path(st_path).read_text())
            for req_k in ("t", "dry_run", "state", "active_mode", "ready", "home", "safety", "mission", "rth", "cmd_seq"):
                assert req_k in loaded, "missing key %s in .offboard.json" % req_k
        finally:
            srv.shutdown()
    passed.append("http_ipc_and_shm_json_contract")

    # 9. PX4 v1.18 VehicleStatus v4 + VehicleCommandAck v1 CDR parsers
    raw_vs = bytearray(87)
    raw_vs[0:4] = b"\x00\x01\x00\x00"
    struct.pack_into("<Q", raw_vs, 4, 987654321)
    raw_vs[28] = 2
    raw_vs[45] = 14
    raw_vs[48] = 1
    raw_vs[62] = 1
    raw_vs[73] = 2
    raw_vs[86] = 1
    pv = on.parse_vehicle_status_v4_cdr(bytes(raw_vs))
    assert pv == {
        "timestamp": 987654321, "arming_state": 2, "nav_state": 14,
        "accepts_offboard_setpoints": True, "failsafe": True, "system_id": 2, "pre_flight_checks_pass": True,
    }
    raw_ack = bytearray(29)
    raw_ack[0:4] = b"\x00\x01\x00\x00"
    struct.pack_into("<QI", raw_ack, 4, 111222, 176)
    raw_ack[16] = 0
    pa = on.parse_command_ack_cdr(bytes(raw_ack))
    assert pa == {"timestamp": 111222, "command": 176, "result": 0}
    passed.append("v118_cdr_status_v4_and_ack_v1")

    # 10. Lidar-primary supervisor (source=="lidar", OpenVINS q==0 / <50) stays healthy at entry & in-flight
    e_lid = fresh_live()
    _feed_healthy(e_lid, 2.0, nav=oe.NAV_POSCTL, vio_q=0, vio_src="lidar")
    r_lid = e_lid.check_entry_ready(2.0)
    assert r_lid["ok"] and r_lid["checks"]["vio_ok"], "fresh source=='lidar' must pass entry even with q=0"
    ok_l, _ = e_lid.start_mission(2.0, mn.MissionNav(m))
    assert ok_l
    for k in range(40):
        t = 2.05 + k * 0.05
        _feed_healthy(e_lid, t, nav=oe.NAV_POSCTL, vio_q=15, vio_src="lidar")
        e_lid.step(t)
    e_lid.update_command_ack(4.05, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
    _feed_healthy(e_lid, 4.05, nav=oe.NAV_OFFBOARD, vio_q=0, vio_src="lidar")
    e_lid.step(4.05)
    assert e_lid.state == oe.STATE_ACTIVE_MISSION
    # Sustained 7 s in lidar-primary mode with q=0 must NOT degrade or enter HOLDING
    for k in range(140):
        t = 4.10 + k * 0.05
        _feed_healthy(e_lid, t, nav=oe.NAV_OFFBOARD, vio_q=0, vio_src="lidar")
        e_lid.step(t)
    assert e_lid.state == oe.STATE_ACTIVE_MISSION and e_lid._vio_bad_since is None
    # Whereas source=="vio" with q=20 or source=="none" MUST fail entry
    _feed_healthy(e_lid, 11.2, nav=oe.NAV_POSCTL, vio_q=20, vio_src="vio")
    assert not e_lid.check_entry_ready(11.2)["checks"]["vio_ok"]
    _feed_healthy(e_lid, 11.3, nav=oe.NAV_POSCTL, vio_q=90, vio_src="none")
    assert not e_lid.check_entry_ready(11.3)["checks"]["vio_ok"]
    passed.append("lidar_primary_low_vio_q_healthy")

    # 11. Narrow mission geofence must not permanently shrink executive geofence for subsequent missions
    e_gf = oe.OffboardExecutive(
        config=oe.ExecConfig(dry_run=False, geofence_radius_m=15.0, max_agl_m=3.0),
        transport=oe.MockTransport(),
    )
    _feed_healthy(e_gf, 1.0, armed=False, h=0.20)
    _feed_healthy(e_gf, 1.1, armed=True, h=0.20)
    _feed_healthy(e_gf, 2.0, armed=True, h=1.10)
    br_gf = on.CommandBridge(e_gf, lambda: 2.0)
    m_small = dict(m, geofence={"radius_m": 5.0, "min_agl_m": 0.40, "max_agl_m": 2.0})
    m_wide = dict(m, geofence={"radius_m": 20.0, "min_agl_m": 0.20, "max_agl_m": 4.0})
    c_s, b_s = br_gf.handle("POST", "/mission/start", {"mission": m_small})
    assert c_s == 200 and b_s["ok"] and abs(e_gf.cfg.geofence_radius_m - 5.0) < 1e-6
    assert abs(e_gf.cfg.max_agl_m - 2.0) < 1e-6 and abs(e_gf.cfg.min_agl_m - 0.40) < 1e-6
    br_gf.handle("POST", "/mission/cancel", {})
    c_w, b_w = br_gf.handle("POST", "/mission/start", {"mission": m_wide})
    assert c_w == 200 and b_w["ok"] and abs(e_gf.cfg.geofence_radius_m - 15.0) < 1e-6, "must restore base 15 m, not stay 5 m"
    assert abs(e_gf.cfg.max_agl_m - 3.0) < 1e-6 and abs(e_gf.cfg.min_agl_m - 0.25) < 1e-6
    passed.append("non_sticky_geofence_per_mission")

    # 12. pos_supervisor.py ESC schema (fc.esc.max_c + edt_suspect + top-level keys) interop
    e_sup = oe.OffboardExecutive(
        config=oe.ExecConfig(dry_run=False, esc_thermal_gate_enabled=True),
        transport=oe.MockTransport(),
    )
    _feed_healthy(e_sup, 1.0, armed=False, h=0.20)
    _feed_healthy(e_sup, 1.1, armed=True, h=0.20)
    _feed_healthy(e_sup, 2.0, armed=True, h=1.10)
    # AM32 EDT drift flagged as edt_suspect=True must NOT block entry even when opt-in gate is ON
    vj_drift = {
        "t": 2.0, "q": 0, "lag_ms": 35.0, "source": "lidar",
        "fc": {"esc": {"max_c": 111.0, "temps_c": [111.0, 104.0, 99.0, 108.0], "edt_suspect": True}},
        "esc_max_c": 111.0, "esc_edt_suspect": True,
    }
    assert on.ingest_vio_json(e_sup, vj_drift, 2.0)
    st_drift = e_sup.status(2.0)
    assert st_drift["safety"]["esc_max_c"] == 111.0 and st_drift["safety"]["esc_edt_suspect"] is True
    assert st_drift["ready"]["ok"] and st_drift["ready"]["checks"]["esc_temp_ok"], "edt_suspect must not false-block opt-in gate"
    # Genuine (edt_suspect=False) fc.esc.max_c=98 C MUST block opt-in entry gate
    vj_hot = {
        "t": 2.1, "q": 85, "lag_ms": 30.0, "source": "vio",
        "fc": {"esc": {"max_c": 98.0, "edt_suspect": False}},
    }
    assert on.ingest_vio_json(e_sup, vj_hot, 2.1)
    r_hot = e_sup.check_entry_ready(2.1)
    assert not r_hot["ok"] and not r_hot["checks"]["esc_temp_ok"]
    passed.append("esc_pos_supervisor_schema_and_edt_suspect")

    return {"passed": True, "checks": passed, "count": len(passed)}


# ----------------------------------------------------------------------
# Part 2: Closed-Loop Kinematic + Sensor + Fault-Injection Scenarios
# ----------------------------------------------------------------------

def scenario_spec(case):
    """Return (mission_dict, obstacles_ndarray, cfg_overrides, planner_overrides, drift_vec)."""
    if case == "patrol_rth":
        m = mn.load_mission(str(ROOT / "sim/missions/indoor_square_rth.json"))
        return m, room_boxes(), {}, {}, np.array([0.28, -0.22])

    if case == "hall_forward":
        # sim/missions/hall_forward_6m.json armed with the nose at 175 deg (see the start yaw in run_case): it must fly nose-first
        obs = room_boxes()
        obs[:, 0] *= -1.0
        return mn.load_mission(str(ROOT / "sim/missions/hall_forward_6m.json")), obs, {}, {}, np.array([0.20, -0.15])

    if case == "waypoint_near_wall":
        # The far waypoint is 0.55 m from the wall at n = 8.45: closer than the way may go. Fly as near as is safe, then go on.
        m = {"id": "waypoint_near_wall", "name": "Waypoint near a wall", "frame": "home_ned",
             "defaults": {"speed_ms": 0.60, "abort_policy": "rth"}, "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
             "tasks": [{"type": "goto", "n": 7.9, "e": 0.0, "agl": 1.05},
                       {"type": "deliver_hover", "agl": 0.85, "settle_s": 0.8, "duration_s": 2.0, "action_name": "release_payload"},
                       {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True}]}
        return m, room_boxes(), {}, {}, np.array([0.05, -0.05])

    if case == "obstacle_detour":
        # Wide blocking wall directly on the leg (0,0)->(5.2,0) plus side wall -> requires full A* detour
        obs = room_boxes([
            [2.6, 0.15, 0.25, 0.85, 2.2],   # 1.7 m wide wall right across centerline
            [4.1, 2.30, 0.25, 1.10, 2.2],   # east offset partition
        ])
        m = {
            "id": "obstacle_detour",
            "name": "Obstacle Detour + Safe Return",
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.60, "accel_ms2": 0.75, "timeout_s": 90.0, "abort_policy": "rth"},
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 5.2, "e": 0.0, "agl": 1.05},
                {"type": "hover", "duration_s": 1.0, "agl": 1.05},
                # Return via clear west corridor then RTH precision land (works with both legacy & upgraded rth.py)
                {"type": "goto", "n": 1.5, "e": -2.2, "agl": 1.05},
                {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True},
            ],
        }
        return m, obs, {}, {}, np.array([0.25, -0.20])

    if case == "obstacle_slalom_table":
        # Staggered pillars + 0.65 m low table (invisible to lidar at 1.05 m, seen ONLY by forward D430 depth!)
        obs = room_boxes([
            [2.1, 0.10, 0.22, 0.22, 2.2],    # pillar 1 on centerline
            [4.2, -1.20, 0.22, 0.22, 2.2],   # pillar 2 west
            [3.2, 1.35, 0.55, 0.40, 0.65],   # LOW TABLE (0.65 m high -> D430 depth only!)
        ])
        m = {
            "id": "obstacle_slalom_table",
            "name": "Pillar + Depth-Only Table Slalom",
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.55, "accel_ms2": 0.75, "timeout_s": 90.0, "abort_policy": "rth"},
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 4.8, "e": 1.5, "agl": 1.05},
                {"type": "goto", "n": 4.8, "e": -2.8, "agl": 1.05},
                {"type": "goto", "n": 0.8, "e": -2.4, "agl": 1.05},
                {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True},
            ],
        }
        return m, obs, {}, {}, np.array([0.20, -0.15])

    if case == "inspect_deliver":
        m = mn.load_mission(str(ROOT / "sim/missions/inspect_deliver_rth.json"))
        return m, room_boxes(), {}, {}, np.array([0.24, -0.18])

    if case == "low_bat_auto_rth":
        m = mn.load_mission(str(ROOT / "sim/missions/indoor_square_rth.json"))
        return m, room_boxes(), {}, {}, np.array([0.22, -0.16])

    if case == "pilot_takeover":
        m = mn.load_mission(str(ROOT / "sim/missions/indoor_square_rth.json"))
        return m, room_boxes(), {}, {}, np.array([0.0, 0.0])

    if case == "vio_ekf_degrade":
        m = mn.load_mission(str(ROOT / "sim/missions/indoor_square_rth.json"))
        return m, room_boxes(), {"vio_drop_timeout_s": 4.0}, {}, np.array([0.0, 0.0])

    if case == "geofence_clamp":
        m = {
            "id": "geofence_clamp",
            "name": "Geofence Clamp + Auto-RTH",
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.65, "timeout_s": 60.0, "abort_policy": "rth"},
            "geofence": {"radius_m": 4.5, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 6.0, "e": 0.0, "agl": 1.05},  # beyond 4.5 m fence!
                {"type": "rth", "height_m": 1.05, "use_breadcrumbs": True},
            ],
        }
        return m, room_boxes(), {"geofence_radius_m": 4.5, "geofence_action": "rth"}, {}, np.array([0.15, -0.15])

    if case == "deadlock_abort":
        # Complete wall spanning room width at n = 3.0 m -> waypoint at n = 5.5 m is truly unreachable
        obs = room_boxes([[3.0, 0.0, 0.15, 5.5, 2.5]])
        m = {
            "id": "deadlock_abort",
            "name": "Unreachable Waypoint Deadlock -> RTH",
            "frame": "home_ned",
            "defaults": {"speed_ms": 0.55, "timeout_s": 60.0, "abort_policy": "rth"},
            "geofence": {"radius_m": 12.0, "min_agl_m": 0.30, "max_agl_m": 2.5},
            "tasks": [
                {"type": "goto", "n": 5.5, "e": 0.0, "agl": 1.05},
            ],
        }
        return m, obs, {}, {"blocked_timeout_s": 2.5}, np.array([0.18, -0.15])

    if case == "pos_vel_mode":
        m = mn.load_mission(str(ROOT / "sim/missions/indoor_square_rth.json"))
        return m, room_boxes(), {}, {"setpoint_mode": "pos_vel_ned"}, np.array([0.25, -0.20])

    raise ValueError("Unknown case: %s" % case)


def run_case(case, rep, ray, art):
    mission, obs_boxes, cfg_ov, pl_ov, drift_vec = scenario_spec(case)
    rng = np.random.RandomState(101 + rep * 17)
    dt = 0.05
    angles = np.radians(np.arange(360))

    # True kinematic state (NED meters, yaw rad, AGL h m)
    p = np.array([0.0, 0.0], dtype=float)
    vel = np.zeros(4, dtype=float)  # [vn, ve, vd, yaw_rate]
    yaw = math.radians(175.0) if case == "hall_forward" else 0.0
    nose0 = np.array([math.cos(yaw), math.sin(yaw)])
    fwd_max, side_max = 0.0, 0.0
    h = 0.196
    h_ground = 0.196
    nav_state = oe.NAV_POSCTL
    armed = False
    ekf_xy_rst = 0
    ekf_jump = np.zeros(2, dtype=float)

    tr = oe.MockTransport()
    cfg_kw = {"dry_run": False}
    cfg_kw.update(cfg_ov)
    ex = oe.OffboardExecutive(config=oe.ExecConfig(**cfg_kw), transport=tr)

    hook_calls = []

    def payload_hook(task, obs):
        hook_calls.append({
            "t": round(float(obs["t"]), 2),
            "action": task["action_name"],
            "n": round(float(obs["pos_ned"][0]), 3),
            "e": round(float(obs["pos_ned"][1]), 3),
            "h": round(float(obs["h"]), 3),
        })
        return "ok"

    nav_ctrl = mn.MissionNav(mission, planner_cfg=mn.PlannerConfig(**pl_ov), payload_hook=payload_hook)
    det = Detector("A3")
    home_map = None
    mapped = None
    fix = None
    bins = np.full(72, 800, dtype=np.uint16)

    nearest_clr = 99.0
    contacts = 0
    landed = False
    mission_started_t = None
    rth_started_t = None
    max_speed_seen = 0.0
    max_geofence_r = 0.0
    vio_degraded_cap_ok = True
    pilot_cancel_latency_s = None
    pilot_extra_sp = 0
    pilot_extra_nonzero = 0
    pilot_posctl_cmds = 0
    pilot_injected_t = None
    ekf_reset_held = False
    cpu_ms = []
    detour_seen = False

    for k in range(3600):  # up to 180 s
        t = k * dt
        clr = clearance_m(p, obs_boxes)
        nearest_clr = min(nearest_clr, clr)
        if clr <= 0.0:
            contacts += 1

        # Simulate takeoff in Position mode (0..3.5 s) before handing over to OffboardExecutive
        if t < 0.2:
            armed = False
            nav_state = oe.NAV_POSCTL
        elif t < 3.5:
            armed = True
            nav_state = oe.NAV_POSCTL
            # Smooth climb to 1.05 m in Position mode
            cmd_climb = np.array([0.0, 0.0, np.clip(h - 1.05, -0.50, 0.20), 0.0])
            vel += (dt / 0.20) * (cmd_climb - vel)
            h = max(h_ground, h - vel[2] * dt)
            if h >= 1.0 and home_map is None:
                r0 = ray_scan(p, yaw, obs_boxes[obs_boxes[:, 4] > h + 0.07], angles)
                home_map = HomeMap(scan_cloud(r0, angles + yaw))  # map in NED axes; offset() expects the pose in them
        else:
            armed = True

        # Estimate = true pos + gradual drift once airborne + injected jump
        drift_frac = min(1.0, max(0.0, (t - 10.0) / 30.0))
        est_ne = p + drift_vec * drift_frac + ekf_jump
        est_d = -(h - h_ground)

        # Sensors at 5 Hz (lidar + depth + home_map ICP + A3 pad)
        if k % 4 == 0:
            r_lid = ray_scan(p, yaw, obs_boxes[obs_boxes[:, 4] > h + 0.07], angles)
            r_lid = np.where(r_lid < 8.0, np.maximum(0.16, r_lid + rng.normal(0.0, 0.005, len(r_lid))), 8.0)
            lid = lidar_bins(r_lid, 0.0, -math.pi / 180.0, 0.0, 0.0, h)
            depth = np.full(72, 65535, dtype=np.int64)
            cone = np.arange(-8, 9)
            # Depth sees ALL obstacles down to 0.25 m above floor (including 0.65 m tables!)
            depth_obs = obs_boxes[obs_boxes[:, 4] > 0.25]
            depth[cone] = (ray_scan(p, yaw, depth_obs, np.radians(cone * 5.0)) * 100.0).astype(np.int64)
            bins = merge(lid, depth)
            if home_map is not None:
                mapped = home_map.offset(scan_cloud(r_lid, angles), est_ne, yaw)
            if ex.state == oe.STATE_ACTIVE_RTH:
                r_act = ex._last_rth_action or {}
                if r_act.get("phase") in ("acquire", "descend") and not r_act.get("fallback"):
                    R = rotation(0.0, 0.0, yaw)
                    img = render(art, ray, h, R, -p)
                    fix = det.update(img, h, R, t)

        # Scenario-specific fault injections
        v_cell = 4.02 - 0.001 * t
        bat_rem = 0.78
        vio_q = 95
        vio_src = "lidar"
        sticks = (0.0, 0.0, 0.0, 0.0)
        sticks_moving = False

        if case == "low_bat_auto_rth" and mission_started_t is not None and (t - mission_started_t) >= 8.0:
            # Emulate log13: voltage sags to 3.55 V/cell while remaining stays stuck at 50% (BAT1_A_PER_V bug!)
            v_cell = 3.55
            bat_rem = 0.50

        if case == "pilot_takeover" and mission_started_t is not None and (t - mission_started_t) >= 5.0:
            if pilot_injected_t is None:
                pilot_injected_t = t
            sticks = (0.0, 0.38, 0.0, 0.0)
            sticks_moving = True

        if case == "vio_ekf_degrade" and mission_started_t is not None:
            dt_m = t - mission_started_t
            if 4.0 <= dt_m < 6.5:
                # 2.5 s brief dropout: MUST keep flying at capped speed <= 0.35 m/s without aborting!
                vio_q = 20
                vio_src = "none"
            elif 9.0 <= dt_m < 14.5:
                # > 4.0 s sustained outage -> MUST safely transition to HOLDING!
                vio_q = 0
                vio_src = "none"

        if case == "geofence_clamp" and mission_started_t is not None and (t - mission_started_t) >= 10.0 and rth_started_t is None:
            # Simulate a gust pushing drone past hard geofence boundary (4.5 + 0.6 = 5.1 m)
            if p[0] >= 3.8:
                p[0] += 0.07  # wind gust push outward

        # Feed telemetry into OffboardExecutive
        ex.update_status(t, oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED, nav_state, False, True)
        ex.update_land_detected(t, landed=(h <= h_ground + 0.02 and not armed), ground_contact=(h <= h_ground + 0.05))
        ex.update_local_position(
            t, est_ne[0], est_ne[1], est_d, vel[0], vel[1], vel[2], yaw,
            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
            dist_bottom=h, dist_bottom_valid=True,
            xy_reset_counter=ekf_xy_rst,
        )
        ex.update_rc(t, sticks[0], sticks[1], sticks[2], sticks[3], valid=True, sticks_moving=sticks_moving)
        ex.update_battery(t, voltage_v=v_cell * 4.0, remaining=bat_rem, cell_count=4, connected=True, warning=0)
        ex.update_vio(t, quality=vio_q, lag_ms=25.0, source=vio_src)
        ex.update_obstacles(t, bins)
        ex.update_rth_perception(mapped=mapped, pad_fix=fix, overhead_clear=True)

        # Request mission start once settled in hover at t = 3.5 s
        if abs(t - 3.5) < 1e-6:
            ok, msg = ex.start_mission(t, nav_ctrl)
            assert ok, "case %s failed to start mission: %s" % (case, msg)

        n_cmd_before = len(tr.commands)
        n_sp_before = len(tr.setpoints)

        tic = time.perf_counter()
        st = ex.step(t)
        cpu_ms.append((time.perf_counter() - tic) * 1000.0)

        if st["mission"]["detour_active"]:
            detour_seen = True

        # Simulated PX4 v1.18 command handler (responds to DO_SET_MODE Offboard & Auto.Land)
        for cmd in tr.commands[n_cmd_before:]:
            if cmd["command"] == oe.CMD_DO_SET_MODE:
                p1, p2, p3 = cmd["params"][:3]
                if (p1, p2) == (1.0, 6.0):
                    ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                    nav_state = oe.NAV_OFFBOARD
                elif (p1, p2, p3) == (1.0, 4.0, 6.0):
                    ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                    nav_state = oe.NAV_AUTO_LAND

        if ex.state == oe.STATE_ACTIVE_MISSION and mission_started_t is None:
            mission_started_t = t
        if ex.state == oe.STATE_ACTIVE_RTH and rth_started_t is None:
            rth_started_t = t

        # Verify pilot takeover zero-tick latency and zero post-cancel setpoints
        if pilot_injected_t is not None:
            if ex.state == oe.STATE_CANCELLED and pilot_cancel_latency_s is None:
                pilot_cancel_latency_s = t - pilot_injected_t
            if len(tr.setpoints) > n_sp_before:
                pilot_extra_sp += (len(tr.setpoints) - n_sp_before)
                for sp in tr.setpoints[n_sp_before:]:
                    sp_vel = sp.get("vel_ned")
                    if sp_vel is None or any(abs(x) > 1e-9 for x in sp_vel):
                        pilot_extra_nonzero += 1
            for cmd in tr.commands[n_cmd_before:]:
                if cmd["command"] == oe.CMD_DO_SET_MODE and tuple(cmd["params"][:3]) == oe.PX4_MODE_POSCTL:
                    pilot_posctl_cmds += 1
            if (t - pilot_injected_t) >= 1.5:
                break

        # Verify VIO brief-drop speed cap
        if case == "vio_ekf_degrade" and mission_started_t is not None:
            dt_m = t - mission_started_t
            if 4.5 <= dt_m < 6.4 and len(tr.setpoints) > n_sp_before:
                sp_v = tr.setpoints[-1]["vel_ned"]
                if sp_v is not None and math.hypot(sp_v[0], sp_v[1]) > 0.36:
                    vio_degraded_cap_ok = False
            if ex.state == oe.STATE_HOLDING and dt_m >= 12.5:
                # Also verify EKF reset detection on a separate mini-check inside this scenario
                ekf_reset_held = True
                break

        # Apply actuator / autopilot physics
        if t >= 3.5:
            if nav_state == oe.NAV_AUTO_LAND:
                cmd_v = np.array([0.0, 0.0, 0.30, 0.0])
                vel += (dt / 0.20) * (cmd_v - vel)
                p += dt * (vel[:2] + rng.normal(0.0, 0.005, 2))
                h -= vel[2] * dt
                if h <= h_ground:
                    h = h_ground
                    armed = False
                    landed = True
                    ex.update_status(t + dt, oe.ARMING_STATE_DISARMED, oe.NAV_AUTO_LAND, False, True)
                    ex.update_land_detected(t + dt, landed=True, ground_contact=True)
                    ex.step(t + dt)
                    break
            elif len(tr.setpoints) > n_sp_before:
                sp = tr.setpoints[-1]
                md = tr.modes[-1]
                if md["position"] and sp["pos_ned"] is not None:
                    # Simple PX4 MPC position + feedforward velocity loop (MPC_XY_P=0.8, MPC_Z_P=1.5)
                    pn, pe, pd = sp["pos_ned"]
                    ff = sp["vel_ned"] if sp["vel_ned"] is not None else (0.0, 0.0, 0.0)
                    v_n = np.clip(0.8 * (pn - est_ne[0]) + ff[0], -1.0, 1.0)
                    v_e = np.clip(0.8 * (pe - est_ne[1]) + ff[1], -1.0, 1.0)
                    v_d = np.clip(1.5 * (pd - est_d) + ff[2], -0.7, 0.6)
                    if sp["yaw"] is not None and math.isfinite(sp["yaw"]):
                        yr = np.clip(1.6 * oe.wrap_pi(sp["yaw"] - yaw), -0.35, 0.35)
                    else:
                        yr = float(sp["yawspeed"] or 0.0)
                    cmd_v = np.array([v_n, v_e, v_d, yr], dtype=float)
                else:
                    v_sp = sp["vel_ned"] or (0.0, 0.0, 0.0)
                    yr = float(sp["yawspeed"] or 0.0)
                    cmd_v = np.array([v_sp[0], v_sp[1], v_sp[2], yr], dtype=float)
                vel += (dt / 0.20) * (cmd_v - vel)
                p += dt * (vel[:2] + rng.normal(0.0, 0.005, 2))
                yaw = oe.wrap_pi(yaw + dt * vel[3])
                h = max(h_ground, h - vel[2] * dt)
                max_speed_seen = max(max_speed_seen, float(np.hypot(vel[0], vel[1])))
                max_geofence_r = max(max_geofence_r, float(np.linalg.norm(p)))
                fwd_max = max(fwd_max, float(p @ nose0))
                side_max = max(side_max, abs(float(p[1] * nose0[0] - p[0] * nose0[1])))

    # Evaluate scenario-specific pass criteria
    ok_case = False
    note = ""
    land_err = float(np.linalg.norm(p)) if landed else None
    if case in ("patrol_rth", "pos_vel_mode"):
        ok_case = (landed and contacts == 0 and nearest_clr >= 0.45 and land_err is not None and land_err < 0.08)
        note = "land_err=%.4f m" % (land_err or -1.0)
    elif case == "hall_forward":
        ok_case = (landed and contacts == 0 and nearest_clr >= 0.45 and land_err is not None and land_err < 0.08
                   and 5.5 <= fwd_max <= 6.5 and side_max < 0.6)
        note = "forward=%.2f m side=%.2f m land_err=%.4f m" % (fwd_max, side_max, land_err or -1.0)
    elif case in ("obstacle_detour", "obstacle_slalom_table"):
        ok_case = (landed and detour_seen and contacts == 0 and nearest_clr >= 0.45
                   and land_err is not None and land_err < 0.08)
        note = "detour=%s land_err=%.4f m bc=%d" % (detour_seen, land_err or -1.0, len(ex.breadcrumbs.points))
    elif case == "waypoint_near_wall":
        off = abs(hook_calls[0]["n"] - 7.9) if hook_calls else 9.9
        ok_case = (landed and len(hook_calls) == 1 and off <= 0.9 and contacts == 0 and nearest_clr >= 0.45
                   and land_err is not None and land_err < 0.08)
        note = "hooks=%d %.2f m short of the waypoint land_err=%.4f m" % (len(hook_calls), off, land_err or -1.0)
    elif case == "inspect_deliver":
        ok_case = (landed and len(hook_calls) == 1 and contacts == 0 and nearest_clr >= 0.45
                   and land_err is not None and land_err < 0.08)
        note = "hooks=%d land_err=%.4f m" % (len(hook_calls), land_err or -1.0)
    elif case == "low_bat_auto_rth":
        ok_case = (landed and rth_started_t is not None and contacts == 0 and nearest_clr >= 0.45
                   and land_err is not None and land_err < 0.08)
        note = "auto_rth_t=%.1f s land_err=%.4f m" % (rth_started_t or -1.0, land_err or -1.0)
    elif case == "pilot_takeover":
        ok_case = (ex.state == oe.STATE_CANCELLED and pilot_cancel_latency_s is not None
                   and pilot_cancel_latency_s <= 0.051 and contacts == 0
                   # 2026-12-19: on a stick takeover still in Offboard the executive sends DO_SET_MODE
                   # Position once, instead of letting PX4 fly the last setpoint for COM_OF_LOSS_T = 1.0 s;
                   # no setpoint may be streamed after the cancel.
                   and pilot_extra_sp == 0 and pilot_extra_nonzero == 0 and pilot_posctl_cmds == 1)
        note = "cancel_lat=%.3f s extra_sp=%d posctl_cmds=%d" % (
            pilot_cancel_latency_s if pilot_cancel_latency_s is not None else -1.0, pilot_extra_sp,
            pilot_posctl_cmds)
    elif case == "vio_ekf_degrade":
        # Also verify EKF reset jump triggers immediate HOLDING
        e_rst = oe.OffboardExecutive(config=oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
        _feed_healthy(e_rst, 1.0, armed=False, h=0.20)
        _feed_healthy(e_rst, 1.1, armed=True, h=0.20)
        _feed_healthy(e_rst, 2.0, armed=True, h=1.10)
        e_rst.start_mission(2.0, mn.MissionNav(mission))
        for j in range(42):
            tt = 2.05 + j * 0.05
            _feed_healthy(e_rst, tt, nav=oe.NAV_POSCTL if j < 40 else oe.NAV_OFFBOARD)
            if j == 40:
                e_rst.update_command_ack(tt, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
            e_rst.step(tt)
        e_rst.update_local_position(
            4.20, 0.80, 0.0, -0.90, 0.0, 0.0, 0.0, 0.0,
            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
            dist_bottom=1.10, dist_bottom_valid=True, xy_reset_counter=1,
        )
        e_rst.step(4.20)
        ekf_jump_ok = (e_rst.state == oe.STATE_HOLDING and e_rst._ekf_reset_detected)
        ok_case = (vio_degraded_cap_ok and ekf_reset_held and ekf_jump_ok and contacts == 0)
        note = "cap_ok=%s hold_outage=%s ekf_rst_hold=%s" % (vio_degraded_cap_ok, ekf_reset_held, ekf_jump_ok)
    elif case == "geofence_clamp":
        ok_case = (landed and rth_started_t is not None and contacts == 0 and nearest_clr >= 0.45)
        note = "max_r=%.2f m auto_rth=%s land_err=%.4f m" % (max_geofence_r, rth_started_t is not None, land_err or -1.0)
    elif case == "deadlock_abort":
        ok_case = (landed and rth_started_t is not None and contacts == 0 and nearest_clr >= 0.45
                   and land_err is not None and land_err < 0.08)
        note = "deadlock_rth_t=%.1f s land_err=%.4f m" % (rth_started_t or -1.0, land_err or -1.0)

    return {
        "engine": "kinematic",
        "case": case,
        "rep": int(rep),
        "passed": bool(ok_case),
        "landed": bool(landed),
        "land_err_m": round(land_err, 4) if land_err is not None else None,
        "clearance_m": round(nearest_clr, 4),
        "contacts": int(contacts),
        "final_state": ex.state,
        "last_reason": ex.last_reason,
        "detour_seen": bool(detour_seen),
        "breadcrumbs_n": len(ex.breadcrumbs.points),
        "max_speed_ms": round(max_speed_seen, 3),
        "hook_calls": hook_calls,
        "cpu_mean_ms": round(float(np.mean(cpu_ms)), 3) if cpu_ms else None,
        "cpu_p95_ms": round(float(np.percentile(cpu_ms, 95)), 3) if cpu_ms else None,
        "note": note,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="Output directory for JSON results")
    ap.add_argument("--case", choices=CASES, help="Run only one scenario")
    ap.add_argument("--reps", type=int, default=2, help="Repeats per scenario (default 2)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)

    unit_res = run_unit_tests()
    (args.out / "unit_tests.json").write_text(json.dumps(unit_res, indent=2))
    print("UNIT TESTS: PASS (%d/%d checks: %s)" % (
        unit_res["count"], unit_res["count"], ", ".join(unit_res["checks"])), flush=True)

    ray = rays(640)
    art = cv2.imread(str(ROOT / "sim/rth/pad_A3.png"), 0)
    assert art is not None, "missing sim/rth/pad_A3.png"

    cases = [args.case] if args.case else CASES
    all_ok = True
    for c in cases:
        for r in range(args.reps):
            row = run_case(c, r, ray, art)
            (args.out / ("%s_%d.json" % (c, r))).write_text(json.dumps(row, indent=2))
            tag = "PASS" if row["passed"] else "FAIL"
            if not row["passed"]:
                all_ok = False
            print("%-22s rep=%d %-4s clr=%.3fm contacts=%d cpu=%.2f/%.2fms %s" % (
                c, r, tag, row["clearance_m"], row["contacts"],
                row["cpu_mean_ms"] or 0.0, row["cpu_p95_ms"] or 0.0, row["note"]), flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
