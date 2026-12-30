#!/usr/bin/env python3
"""ROS 2 / uXRCE-DDS node wrapper for OffboardExecutive + MissionNav + RTH.

Runs inside drone-ros:vio (ROS 2 Humble on Jetson Nano) or on the laptop (ROS 2 Jazzy SITL).
Exposes the Contract #8 local HTTP control API on 127.0.0.1:14680 (for bench_ctl.py ->
flight_console.py) and writes /dev/shm/drone_vio/.offboard.json atomically at 5 Hz (tmpfs RAM).

SAFETY DEFAULTS:
  - --dry-run is ON by default (shadow mode: zero messages published to /fmu/in/offboard_control_mode,
    /fmu/in/trajectory_setpoint, or /fmu/in/vehicle_command). Pass --enable-live explicitly to publish.
  - NEVER sends VEHICLE_CMD_COMPONENT_ARM_DISARM (enforced in both OffboardExecutive and transport).
  - Pre-loading a mission with --mission only stages it; flight starts ONLY on POST /mission/start
    while airborne in Position mode with SB middle, sticks centered, and all readiness checks passing.

PX4 v1.18 compatibility:
  - Subscribes to versioned uXRCE-DDS topics (_v1 / _v4) automatically.
  - Parses /fmu/out/vehicle_status_v4 via raw CDR fallback when running against older v1.17 px4_msgs
    (e.g., laptop Jazzy ros2_ws talking to PX4 v1.18 SITL), and natively when v1.18 px4_msgs matches.
  - Uses px4_cdr.PolledSubs (--poll-hz 25) on the Jetson Nano so high-rate DDS topics do not wake
    rclpy's Python executor on every message (docs/gotchas.md).

Started by vio_bench.sh --px4 (dry-run, --shadow-follow) since 2026-12-19; --no-offboard leaves it out.
  - RTH A* runs on a worker thread (rth.py async_plan; --sync-plan for the old in-tick planning). Nano,
    load 8.6, dense-clutter replay: worst 20 Hz step 778 ms -> 54 ms; real sess257 stream 570 -> 42 ms.
  - Idle (no task) the full tick runs at 5 Hz and DDS is drained only from the tick: 9 % of a Nano core
    (23 % at 20 Hz with a separate 25 Hz drain timer). .offboard.json "node" gives tick p50/p95/max ms.
  - --log DIR writes offboard_<t>.jsonl, one line per tick while a task is active (state, RTH phase,
    command, pose, nearest obstacle, tick ms), for comparing a shadow RTH with the flight.
  - --shadow-follow (dry-run only): sticks do not cancel the shadow task; mode changes still do.

Python 3.6-safe; rclpy and px4_msgs are imported only inside main() / Ros2DdsTransport.
"""
import argparse
import collections
import json
import math
import os
import re
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from mission_nav import MissionNav, PlannerConfig, load_mission, validate_mission  # noqa: E402
from offboard_exec import (  # noqa: E402
    CMD_COMPONENT_ARM_DISARM,
    ExecConfig,
    NAN,
    OBS_NB,
    OffboardExecutive,
    OffboardTransport,
    write_status_atomic,
)


def parse_vehicle_status_v4_cdr(raw):
    """Fast CDR unpacker for PX4 v1.18 VehicleStatus (MESSAGE_VERSION = 4, little-endian).

    Live-verified against PX4 v1.18 /fmu/out/vehicle_status_v4 (88 bytes total):
      abs  4..11: uint64 timestamp
      abs 12..19: uint64 armed_time
      abs 28:     uint8  arming_state
      abs 44:     uint8  nav_state_user_intention
      abs 45:     uint8  nav_state
      abs 48:     bool   accepts_offboard_setpoints
      abs 62:     bool   failsafe
      abs 73:     uint8  system_id
      abs 86:     bool   pre_flight_checks_pass (total len >= 87)
    Returns dict or None.
    """
    if raw is None or len(raw) < 87 or raw[:2] != b"\x00\x01":
        return None
    ts = struct.unpack_from("<Q", raw, 4)[0]
    return {
        "timestamp": int(ts),
        "armed_time": int(struct.unpack_from("<Q", raw, 12)[0]),
        "arming_state": int(raw[28]),
        "nav_wanted": int(raw[44]),
        "nav_state": int(raw[45]),
        "accepts_offboard_setpoints": bool(raw[48]),
        "failsafe": bool(raw[62]),
        "system_id": int(raw[73]) if int(raw[73]) > 0 else 1,
        "pre_flight_checks_pass": bool(raw[86]),
    }


def parse_command_ack_cdr(raw):
    """Fast CDR unpacker for PX4 v1.17/v1.18 VehicleCommandAck (identical binary prefix).

      abs  4..11: uint64 timestamp
      abs 12..15: uint32 command
      abs 16:     uint8  result
    """
    if raw is None or len(raw) < 17 or raw[:2] != b"\x00\x01":
        return None
    ts, cmd = struct.unpack_from("<QI", raw, 4)
    return {"timestamp": int(ts), "command": int(cmd), "result": int(raw[16])}


def _read_json_safe(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


_FEAT_WHY_RE = re.compile(r"\bfeat\s+(\d+)\b")


def _extract_vio_n_feat(vj):
    """Extract fresh OpenVINS feature count from .vio_px4.json (`vio_n_feat` / `n_feat` / `vio_why`)."""
    for key in ("vio_n_feat", "n_feat"):
        val = vj.get(key)
        if val is not None and not isinstance(val, bool):
            try:
                f = float(val)
                if math.isfinite(f) and f >= 0.0:
                    return int(round(f))
            except (TypeError, ValueError):
                pass
    for key in ("vio_why", "why"):
        txt = vj.get(key)
        if isinstance(txt, str) and "feat" in txt:
            m = _FEAT_WHY_RE.search(txt)
            if m:
                return int(m.group(1))
    return None


def ingest_vio_json(executive, vj, t_sample):
    """Ingest pos_supervisor.py / vio_px4.py .vio_px4.json snapshot (source/q/vio_q/vio_n_feat/lag/att_deg + ESC).

    Compatible with pos_supervisor.py (source + vio_q + vio_n_feat + fc.esc.{age,max_c,temps_c,edt_suspect} +
    top-level esc_max_c/esc_temps_c/esc_edt_suspect + att_deg), legacy vio_px4.py (no 'source' key), and older
    schemas (fc.esc.esc_max_c).
    """
    if not isinstance(vj, dict):
        return False
    raw_q = vj.get("q", 0)
    raw_lag = vj.get("lag_ms", 0.0)
    raw_vq = vj.get("vio_q")
    n_feat = _extract_vio_n_feat(vj)
    if "source" in vj:
        src = vj.get("source") or "none"
    else:
        # Legacy vio_px4.py omits 'source' and writes q + waiting_fc directly.
        try:
            q_num = float(raw_q) if raw_q is not None else 0.0
        except (TypeError, ValueError):
            q_num = 0.0
        src = "vio" if (math.isfinite(q_num) and q_num > 0.0 and not vj.get("waiting_fc")) else "none"
    executive.update_vio(
        t_sample,
        quality=raw_q if raw_q is not None else 0,
        lag_ms=raw_lag if raw_lag is not None else 0.0,
        source=src,
        ekf_vel_suspect=bool(vj.get("ekf_vel_suspect")),
        vio_q=raw_vq,
        n_feat=n_feat,
        vel_src=vj.get("vel_src"),
    )
    if hasattr(executive, "update_source_pos"):
        # vio_pos is what the EKF gets only while a source is active; holdover and land repeat the EKF's own position
        own = str(src) not in ("none", "holdover", "land") and isinstance(vj.get("vio_pos"), (list, tuple))
        ep, age = vj.get("ekf_pos"), vj.get("ekf_age")
        ep_ok = isinstance(ep, (list, tuple)) and len(ep) >= 2 and isinstance(age, (int, float)) and age <= 0.5
        executive.update_source_pos(t_sample, vj["vio_pos"] if own and len(vj["vio_pos"]) >= 2 else None, ep if ep_ok else None)
    if hasattr(executive, "update_home_anchor"):
        executive.update_home_anchor(t_sample, vj.get("home_anchor"))
    on_map = str(src) in ("lidar", "lidar_r2")          # "lidar_odom" is no map
    if hasattr(executive, "update_trail_anchor"):
        executive.update_trail_anchor(t_sample, vj.get("trail_anchor"), on_map, own_map=bool(vj.get("map_self")))
    if hasattr(executive, "update_map_place"):
        executive.update_map_place(t_sample, vj.get("map_place"))
    if hasattr(executive, "update_map_owed"):
        executive.update_map_owed(t_sample, vj.get("corr_m") if on_map else None)
    att_deg = vj.get("att_deg")
    if isinstance(att_deg, (list, tuple)) and len(att_deg) >= 2 and hasattr(executive, "update_attitude"):
        try:
            r_deg = float(att_deg[0])
            p_deg = float(att_deg[1])
            if math.isfinite(r_deg) and math.isfinite(p_deg):
                executive.update_attitude(t_sample, math.radians(r_deg), math.radians(p_deg))
        except (TypeError, ValueError):
            pass
    fc_raw = vj.get("fc")
    fc_dict = fc_raw if isinstance(fc_raw, dict) else {}
    esc_raw = fc_dict.get("esc")
    has_fc_esc = isinstance(esc_raw, dict) and bool(esc_raw)
    fc_esc = esc_raw if has_fc_esc else {}
    fc_esc_fresh = has_fc_esc
    esc_age_s = 0.0
    if fc_esc_fresh and "age" in fc_esc and fc_esc.get("age") is not None:
        try:
            esc_age_s = float(fc_esc.get("age"))
            if not math.isfinite(esc_age_s) or esc_age_s < 0.0 or esc_age_s > executive.cfg.max_esc_age_s:
                fc_esc_fresh = False
        except (TypeError, ValueError):
            fc_esc_fresh = False
    if has_fc_esc and not fc_esc_fresh:
        # pos_supervisor.py also populates top-level esc_max_c/esc_temps_c for age < 5.0 s:
        # never fall through to top-level fields with age=0 when fc.esc explicitly failed freshness!
        return True
    if not fc_esc_fresh:
        fc_esc = {}
        esc_age_s = 0.0
    edt_suspect = bool(fc_esc.get("edt_suspect") or vj.get("esc_edt_suspect"))
    temps = fc_esc.get("temps_c") or fc_esc.get("esc_temps_c") or vj.get("esc_temps_c")
    rpms = fc_esc.get("rpms")
    max_c = fc_esc.get("max_c")
    if max_c is None:
        max_c = fc_esc.get("esc_max_c")
    if max_c is None:
        max_c = vj.get("esc_max_c")
    t_esc = float(t_sample) - esc_age_s
    if isinstance(temps, (list, tuple)) and temps:
        executive.update_esc(t_esc, temps, edt_suspect=edt_suspect, rpms=rpms)
    elif max_c is not None:
        executive.update_esc(t_esc, [max_c], edt_suspect=edt_suspect, rpms=rpms)
    return True


def ingest_pad_json(executive, pj, t_sample):
    """Ingest optional belly precision-pad detector snapshot (.pad_fix.json -> update_pad_fix)."""
    if not isinstance(pj, dict) or not hasattr(executive, "update_pad_fix"):
        return False
    fix = pj.get("fix") if "fix" in pj else pj
    if fix is None:
        executive.update_pad_fix(t_sample, None)
        return True
    if not isinstance(fix, dict):
        return False
    executive.update_pad_fix(t_sample, fix)
    return True


def ingest_shm_files(executive, vio_path, obs_path, t_now, last_shm, now_wall=None, read_obs=True,
                     pad_path=None, ir_tex_path=None):
    """Read pos_supervisor (.vio_px4.json), obstacle_px4 (.obstacles.json), optional .pad_fix.json,
    and optional rs_ir_pub (.ir_texture.json) from tmpfs.

    Guards against stale snapshots (>= 5.0 s; > 1.0 s for .ir_texture.json), corrupt future
    timestamps (> now_wall + 2.0 s), and backward wall-clock jumps (< prev - 2.0 s).
    Returns (vio_ingested, obs_ingested).
    """
    if now_wall is None:
        now_wall = time.time()
    vio_ok = False
    obs_ok = False
    if vio_path:
        vj = _read_json_safe(vio_path)
        if isinstance(vj, dict):
            try:
                vt = float(vj.get("t"))
            except (TypeError, ValueError):
                vt = float("nan")
            if math.isfinite(vt) and (vt - now_wall) <= 2.0:
                if vt < last_shm.get("vio_t", 0.0) - 2.0:
                    last_shm["vio_t"] = 0.0
                if vt > last_shm.get("vio_t", 0.0):
                    age_w = max(0.0, now_wall - vt)
                    if age_w < 5.0:
                        last_shm["vio_t"] = vt
                        vio_ok = ingest_vio_json(executive, vj, t_now - age_w)
    if obs_path and read_obs:
        oj = _read_json_safe(obs_path)
        if isinstance(oj, dict):
            try:
                ot = float(oj.get("t"))
            except (TypeError, ValueError):
                ot = float("nan")
            if math.isfinite(ot) and (ot - now_wall) <= 2.0:
                if ot < last_shm.get("obs_t", 0.0) - 2.0:
                    last_shm["obs_t"] = 0.0
                if ot > last_shm.get("obs_t", 0.0):
                    age_w = max(0.0, now_wall - ot)
                    bins = oj.get("bins")
                    if age_w < 5.0 and isinstance(bins, list) and len(bins) == OBS_NB:
                        last_shm["obs_t"] = ot
                        # "depth_on" false = started without the depth camera: not a fault
                        dep = oj.get("depth") if oj.get("depth_on") else None
                        executive.update_obstacles(t_now - age_w, bins, depth=dep)
                        executive.update_people(t_now - age_w, oj.get("people"), oj.get("people_age"))
                        obs_ok = True
    marker = executive.wants_marker() if pad_path and hasattr(executive, "wants_marker") else None
    if pad_path and (marker or getattr(executive.cfg, "pad_guidance_enabled", False)):
        pj = _read_json_safe(pad_path)
        if isinstance(pj, dict):
            try:
                pt = float(pj.get("t"))
            except (TypeError, ValueError):
                pt = float("nan")
            if math.isfinite(pt) and (pt - now_wall) <= 2.0:
                if pt < last_shm.get("pad_t", 0.0) - 2.0:
                    last_shm["pad_t"] = 0.0
                if pt > last_shm.get("pad_t", 0.0):
                    age_w = max(0.0, now_wall - pt)
                    if age_w < 2.0:
                        last_shm["pad_t"] = pt
                        if marker:
                            executive.update_marker_fix(t_now - age_w, pj.get("fix"))
                        else:
                            ingest_pad_json(executive, pj, t_now - age_w)
    if ir_tex_path and hasattr(executive, "update_ir_texture"):
        tj = _read_json_safe(ir_tex_path)
        if isinstance(tj, dict):
            try:
                it = float(tj.get("t"))
            except (TypeError, ValueError):
                it = float("nan")
            if math.isfinite(it) and (it - now_wall) <= 2.0:
                if it < last_shm.get("ir_tex_t", 0.0) - 2.0:
                    last_shm["ir_tex_t"] = 0.0
                if it > last_shm.get("ir_tex_t", 0.0):
                    age_w = max(0.0, now_wall - it)
                    if age_w <= 1.0:
                        if executive.update_ir_texture(t_now - age_w, tj):
                            last_shm["ir_tex_t"] = it
    return vio_ok, obs_ok


class LocalPositionExtParser(object):
    """Extends px4_cdr.LocalPositionParser with heading and z_reset_counter (self-verifying CDR)."""

    def __init__(self, msg_cls):
        from px4_cdr import LocalPositionParser, _find_bytes, _find_u8
        from rclpy.serialization import serialize_message

        self._base = LocalPositionParser(msg_cls)
        m = msg_cls()
        m.heading = 1.375
        raw = serialize_message(m)
        self._o_hdg = _find_bytes(raw, struct.pack("<f", 1.375), "VLP.heading")
        self._o_z_rst = _find_u8(msg_cls, "z_reset_counter")
        self._st_f = struct.Struct("<f")
        m.z_reset_counter = 5
        raw2 = serialize_message(m)
        got = self.unpack(raw2)
        assert abs(got[17] - 1.375) < 1e-6 and got[18] == 5

    def unpack(self, raw):
        base = self._base.unpack(raw)
        hdg = self._st_f.unpack_from(raw, self._o_hdg)[0]
        z_rst = raw[self._o_z_rst]
        return base + (hdg, z_rst)


class ManualControlExtParser(object):
    """Extends px4_cdr.ManualControlParser with sticks_moving bool (PX4 v1.18 MAN_OVERRIDE_SPD)."""

    def __init__(self, msg_cls):
        from px4_cdr import ManualControlParser, _find_bool

        self._base = ManualControlParser(msg_cls)
        try:
            self._o_moving = _find_bool(msg_cls, "sticks_moving")
        except Exception:  # noqa: BLE001
            self._o_moving = None

    def unpack(self, raw):
        base = self._base.unpack(raw)
        moving = bool(raw[self._o_moving]) if (self._o_moving is not None and len(raw) > self._o_moving) else False
        return base + (moving,)


class Ros2DdsTransport(OffboardTransport):
    """PX4 v1.18 uXRCE-DDS publisher for OffboardControlMode, TrajectorySetpoint, VehicleCommand."""

    def __init__(self, node, now_us_fn):
        from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        self._node = node
        self._now_us = now_us_fn
        self._OffboardControlMode = OffboardControlMode
        self._TrajectorySetpoint = TrajectorySetpoint
        self._VehicleCommand = VehicleCommand
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._pub_mode = node.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self._pub_sp = node.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
        self._pub_cmd = node.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
        self.target_system = 1

    def set_target_system(self, sys_id):
        if sys_id is not None and int(sys_id) > 0:
            self.target_system = int(sys_id)

    def publish_offboard_control_mode(self, t_s, position, velocity, acceleration=False,
                                      attitude=False, body_rate=False):
        m = self._OffboardControlMode()
        m.timestamp = int(self._now_us())
        m.position = bool(position)
        m.velocity = bool(velocity)
        m.acceleration = bool(acceleration)
        m.attitude = bool(attitude)
        m.body_rate = bool(body_rate)
        self._pub_mode.publish(m)

    def publish_trajectory_setpoint(self, t_s, pos_ned=None, vel_ned=None, acc_ned=None,
                                    yaw=None, yawspeed=None):
        m = self._TrajectorySetpoint()
        m.timestamp = int(self._now_us())
        m.position = [float(x) for x in pos_ned] if pos_ned is not None else [NAN, NAN, NAN]
        m.velocity = [float(x) for x in vel_ned] if vel_ned is not None else [NAN, NAN, NAN]
        m.acceleration = [float(x) for x in acc_ned] if acc_ned is not None else [NAN, NAN, NAN]
        m.yaw = float(yaw) if yaw is not None else NAN
        m.yawspeed = float(yawspeed) if yawspeed is not None else NAN
        self._pub_sp.publish(m)

    def publish_vehicle_command(self, t_s, command, param1=0.0, param2=0.0, param3=0.0,
                                param4=0.0, param5=0.0, param6=0.0, param7=0.0):
        if int(command) == CMD_COMPONENT_ARM_DISARM:
            raise RuntimeError("SAFETY VIOLATION: Ros2DdsTransport refuses ARM/DISARM command")
        m = self._VehicleCommand()
        m.timestamp = int(self._now_us())
        m.command = int(command)
        m.param1 = float(param1)
        m.param2 = float(param2)
        m.param3 = float(param3)
        m.param4 = float(param4)
        m.param5 = float(param5)
        m.param6 = float(param6)
        m.param7 = float(param7)
        m.target_system = int(self.target_system)
        m.target_component = 1
        m.source_system = int(self.target_system)
        m.source_component = 1
        m.from_external = True
        self._pub_cmd.publish(m)


class CommandBridge(object):
    """Thread-safe controller bridge between the :14680 HTTP IPC server and OffboardExecutive."""

    def __init__(self, executive, now_fn, planner_cfg=None, payload_hook=None):
        self.exec = executive
        self.now_fn = now_fn
        self.planner_cfg = planner_cfg or PlannerConfig()
        self.payload_hook = payload_hook
        self.lock = threading.Lock()
        self.staged_mission = None
        # Preserve base executive geofence limits so narrower missions never shrink them permanently
        self._base_geofence_r = float(self.exec.cfg.geofence_radius_m)
        self._base_min_agl_m = float(self.exec.cfg.min_agl_m)
        self._base_max_agl_m = float(self.exec.cfg.max_agl_m)

    def handle(self, method, path, req):
        req = req if isinstance(req, dict) else {}
        with self.lock:
            t = float(self.now_fn())
            if method == "GET" and path == "/status":
                st = self.exec.status(t)
                st["staged_mission_id"] = self.staged_mission["id"] if self.staged_mission else None
                return 200, st

            if method != "POST":
                return 404, {"ok": False, "msg": "not found", "state": self.exec.state}

            if path == "/mission/upload":
                m_raw = req.get("mission", req)
                ok, errs, norm = validate_mission(m_raw)
                if not ok:
                    return 400, {"ok": False, "msg": "; ".join(errs), "state": self.exec.state}
                self.staged_mission = norm
                return 200, {"ok": True, "msg": "staged mission '%s' (%d tasks)" % (norm["name"], len(norm["tasks"])),
                             "state": self.exec.state, "mission_id": norm["id"]}

            if path == "/mission/start":
                if "mission" in req and req["mission"] is not None:
                    ok, errs, norm = validate_mission(req["mission"])
                    if not ok:
                        return 400, {"ok": False, "msg": "; ".join(errs), "state": self.exec.state}
                    self.staged_mission = norm
                if self.staged_mission is None:
                    return 400, {"ok": False, "msg": "no mission uploaded/staged", "state": self.exec.state}
                # Apply mission geofence relative to base limits; restore on start failure so rejected
                # missions never leak narrowed geofence limits onto executive config.
                prev_gf = (
                    float(self.exec.cfg.geofence_radius_m),
                    float(self.exec.cfg.min_agl_m),
                    float(self.exec.cfg.max_agl_m),
                )
                gf = self.staged_mission.get("geofence") or {}
                self.exec.cfg.geofence_radius_m = min(
                    self._base_geofence_r, float(gf.get("radius_m", self._base_geofence_r)))
                self.exec.cfg.min_agl_m = max(
                    self._base_min_agl_m, float(gf.get("min_agl_m", self._base_min_agl_m)))
                self.exec.cfg.max_agl_m = min(
                    self._base_max_agl_m, float(gf.get("max_agl_m", self._base_max_agl_m)))
                nav = MissionNav(self.staged_mission, planner_cfg=self.planner_cfg, payload_hook=self.payload_hook)
                ok, msg = self.exec.start_mission(t, nav)
                if not ok:
                    self.exec.cfg.geofence_radius_m, self.exec.cfg.min_agl_m, self.exec.cfg.max_agl_m = prev_gf
                else:       # the executive takes these back when the mission is over
                    self.exec.base_limits = (self._base_geofence_r, self._base_min_agl_m, self._base_max_agl_m)
                return (200 if ok else 409), {"ok": ok, "msg": msg, "state": self.exec.state}

            if path == "/mission/pause":
                ok, msg = self.exec.pause_mission(t)
                return (200 if ok else 409), {"ok": ok, "msg": msg, "state": self.exec.state}

            if path == "/mission/resume":
                ok, msg = self.exec.resume_mission(t)
                return (200 if ok else 409), {"ok": ok, "msg": msg, "state": self.exec.state}

            if path in ("/mission/cancel", "/rth/cancel"):
                ok, msg = self.exec.cancel(t, reason="http_cancel:" + path, pilot=False)
                return 200, {"ok": ok, "msg": msg, "state": self.exec.state}

            if path == "/rth/start":
                raw_h = req.get("height_m", 1.5)  # console sends 1.5 m since 2026-12-19
                try:
                    height_m = float(raw_h)
                except (TypeError, ValueError):
                    return 400, {"ok": False, "msg": "invalid height_m", "state": self.exec.state}
                if not math.isfinite(height_m):
                    return 400, {"ok": False, "msg": "non-finite height_m", "state": self.exec.state}
                prev_gf = (
                    float(self.exec.cfg.geofence_radius_m),
                    float(self.exec.cfg.min_agl_m),
                    float(self.exec.cfg.max_agl_m),
                )
                if self.exec.state not in ("ACTIVE_MISSION", "HOLDING"):
                    self.exec.cfg.geofence_radius_m = self._base_geofence_r
                    self.exec.cfg.min_agl_m = self._base_min_agl_m
                    self.exec.cfg.max_agl_m = self._base_max_agl_m
                use_bc = bool(req.get("use_breadcrumbs", True))
                ok, msg = self.exec.start_rth(t, height_m=height_m, use_breadcrumbs=use_bc, reason="http_rth_start")
                if not ok:
                    self.exec.cfg.geofence_radius_m, self.exec.cfg.min_agl_m, self.exec.cfg.max_agl_m = prev_gf
                    code = 400 if "invalid RTH height_m" in msg else 409
                    return code, {"ok": False, "msg": msg, "state": self.exec.state}
                return 200, {"ok": True, "msg": msg, "state": self.exec.state}

            if path == "/live/set":
                live = req.get("live")
                if not isinstance(live, bool):
                    return 400, {"ok": False, "msg": "live must be true or false", "state": self.exec.state}
                ok, msg = self.exec.set_live(t, live)
                return (200 if ok else 409), {"ok": ok, "msg": msg, "state": self.exec.state,
                                              "dry_run": bool(self.exec.cfg.dry_run)}

            if path == "/pad/set":
                enabled = req.get("enabled")
                if not isinstance(enabled, bool):
                    return 400, {"ok": False, "msg": "enabled must be true or false", "state": self.exec.state}
                ok, msg = self.exec.set_pad_guidance(t, enabled)
                return (200 if ok else 409), {"ok": ok, "msg": msg, "state": self.exec.state,
                                              "pad_guidance_enabled": bool(self.exec.cfg.pad_guidance_enabled)}

            if path == "/home/set":
                ok, msg = self.exec.set_home(
                    t, n=req.get("n"), e=req.get("e"), d=req.get("d"), yaw=req.get("yaw"))
                return (200 if ok else 400), {"ok": ok, "msg": msg, "state": self.exec.state}

            return 404, {"ok": False, "msg": "unknown endpoint %s" % path, "state": self.exec.state}


class _IpcServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_ipc_server(bridge, host="127.0.0.1", port=14680):
    """Start loopback-only HTTP IPC server for bench_ctl.py on a background daemon thread."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 10

        def log_message(self, *args):
            pass

        def _reply(self, code, obj):
            body = json.dumps(obj, allow_nan=False).encode("utf-8")
            try:
                self.send_response(int(code))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                self.close_connection = True

        def do_GET(self):
            path = self.path.split("?")[0]
            code, obj = bridge.handle("GET", path, {})
            self._reply(code, obj)

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._reply(400, {"ok": False, "msg": "invalid Content-Length"})
                return
            if n < 0 or n > 2 * 1024 * 1024:
                self._reply(413 if n > 0 else 400, {"ok": False, "msg": "invalid Content-Length"})
                return
            try:
                req = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n > 0 else {}
            except ValueError:
                self._reply(400, {"ok": False, "msg": "invalid JSON body"})
                return
            if not isinstance(req, dict):
                self._reply(400, {"ok": False, "msg": "JSON body must be an object"})
                return
            code, obj = bridge.handle("POST", path, req)
            self._reply(code, obj)

    srv = _IpcServer((host, int(port)), Handler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enable-live", action="store_true",
                    help="EXPLICIT opt-in to publish /fmu/in/* Offboard commands (OFF = safe dry-run shadow mode)")
    ap.add_argument("--sim", action="store_true", help="SITL mode: use /clock and direct ROS callbacks")
    ap.add_argument("--rate", type=float, default=20.0, help="Offboard executive loop rate, Hz (default 20)")
    ap.add_argument("--poll-hz", type=float, default=25.0,
                    help="PolledSubs drain rate on Jetson Nano (0 = callbacks; ignored with --sim)")
    ap.add_argument("--http-port", type=int, default=14680, help="Loopback HTTP IPC port for bench_ctl.py")
    ap.add_argument("--state-file", default="/dev/shm/drone_vio/.offboard.json",
                    help="Atomic tmpfs JSON status path read by bench_ctl.py /flight")
    ap.add_argument("--vio-state", default="/dev/shm/drone_vio/.vio_px4.json",
                    help="pos_supervisor.py state JSON (source/quality/lag/ESC temps)")
    ap.add_argument("--obs-state", default="/dev/shm/drone_vio/.obstacles.json",
                    help="obstacle_px4.py state JSON (72-bin obstacle array)")
    ap.add_argument("--pad-state", default="/dev/shm/drone_vio/.pad_fix.json",
                    help="optional belly precision-pad detector JSON (used only when --enable-pad-guidance is set)")
    ap.add_argument("--ir-tex-state", default="/dev/shm/drone_vio/.ir_texture.json",
                    help="rs_ir_pub.py IR visual texture JSON for active perception yaw")
    ap.add_argument("--enable-pad-guidance", action="store_true",
                    help="opt-in gated A3 belly precision-pad terminal guidance (auto-fallback if no pad seen)")
    ap.add_argument("--bat-sag-comp", action="store_true",
                    help="enable bounded R_int battery sag compensation for low/crit gating (3.30 V/c hard floor)")
    ap.add_argument("--obs-topic", action="store_true",
                    help="Also subscribe directly to /fmu/in/obstacle_distance (useful in SITL)")
    ap.add_argument("--no-vio-req", action="store_true", help="Allow running without VIO supervisor (flow-only SITL)")
    ap.add_argument("--no-bat-req", action="store_true", help="Allow running without battery telemetry (SITL)")
    ap.add_argument("--no-return-charge", action="store_true",
                    help="do not turn home, or refuse a route, when the pack does not cover the way back")
    ap.add_argument("--no-rc-req", action="store_true", help="Allow running without RC manual_control (SITL)")
    ap.add_argument("--mission", default="", help="Optional mission JSON/YAML to pre-stage (does NOT auto-start)")
    ap.add_argument("--geofence-r", type=float, default=15.0, help="Geofence cylinder radius from home, m")
    ap.add_argument("--vel-aid-mission", action="store_true",
                    help="a mission also goes on (0.35 m/s, up to 30 s) on belly velocity when the position is lost, as RTH does; "
                         "default: it holds after 5 s and goes on when the position is back")
    ap.add_argument("--max-agl", type=float, default=3.0, help="Maximum AGL ceiling, m")
    ap.add_argument("--shadow-follow", action="store_true",
                    help="dry-run only: sticks do not cancel the shadow RTH/mission, so a hand-flown return can be "
                         "compared with what the controller would command (mode changes still cancel)")
    ap.add_argument("--sync-plan", action="store_true",
                    help="run RTH A* inside the 20 Hz tick (old behaviour; on the Nano a failed plan took up to 0.9 s)")
    ap.add_argument("--log", default="",
                    help="directory for offboard_<stamp>.jsonl: one line per tick while autonomy is active "
                         "(state, RTH phase, command, pose, obstacles, tick ms), buffered, ~2 KB/s")
    args = ap.parse_args()

    # RTH A* on a worker thread (rth.py async_plan, 2026-12-19 Nano timing) and a short GIL switch interval so
    # the 20 Hz tick gets the interpreter back within ~2 ms while the planner thread runs.
    import rth as rth_mod
    rth_mod.RTH_DEFAULTS["async_plan"] = not args.sync_plan
    sys.setswitchinterval(0.002)

    import rclpy
    import px4_msgs.msg as px4m
    from rclpy.clock import Clock, ClockType
    from rclpy.executors import ExternalShutdownException
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.serialization import deserialize_message
    from px4_cdr import LeanLoop, PolledSubs

    rclpy.init()
    node = rclpy.create_node("offboard_exec", parameter_overrides=[Parameter("use_sim_time", value=args.sim)])
    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )
    poll = PolledSubs(node) if (args.poll_hz > 0 and not args.sim) else None

    fc_clk = {"ts_us": 0, "mono": 0.0}

    def note_fc_ts(ts_us):
        if ts_us and int(ts_us) > 0:
            fc_clk["ts_us"] = int(ts_us)
            fc_clk["mono"] = time.monotonic()

    def now_s():
        if args.sim:
            return node.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def now_us():
        if fc_clk["ts_us"] > 0:
            return fc_clk["ts_us"] + max(0, int((time.monotonic() - fc_clk["mono"]) * 1e6))
        return int(node.get_clock().now().nanoseconds // 1000)

    cfg = ExecConfig(
        dry_run=(not args.enable_live),
        rate_hz=args.rate,
        require_vio=(not args.no_vio_req),
        require_battery=(not args.no_bat_req),
        require_rc=(not args.no_rc_req),
        return_charge_check=(not args.no_return_charge),
        geofence_radius_m=args.geofence_r,
        vel_aid_mission=args.vel_aid_mission,
        max_agl_m=args.max_agl,
        dry_run_shadow_follow=bool(args.shadow_follow),
        pad_guidance_enabled=bool(args.enable_pad_guidance),
        bat_sag_comp_enabled=bool(args.bat_sag_comp),
    )
    transport = Ros2DdsTransport(node, now_us)
    executive = OffboardExecutive(config=cfg, transport=transport)
    bridge = CommandBridge(executive, now_s)
    # Home and the way out of the running flight, once a second in RAM: a program that starts again in the air takes them back.
    flight_file = os.path.join(os.path.dirname(args.state_file), ".offboard_flight.json") if args.state_file else ""
    executive.join_flight(_read_json_safe(flight_file) if flight_file else None)
    flight_w = {"t": 0.0}

    if args.mission:
        m_loaded = load_mission(args.mission)
        bridge.staged_mission = m_loaded
        print("offboard_node: pre-staged mission '%s' (%d tasks, NOT started)" % (
            m_loaded["name"], len(m_loaded["tasks"])), flush=True)

    def subscribe(msg_type, topic, cb, q, raw=False, keep_all=False):
        if poll is not None:
            return poll.subscribe(msg_type, topic, cb, q, raw=raw, keep_all=keep_all)
        return node.create_subscription(msg_type, topic, cb, q, raw=raw)

    def unsubscribe(sub):
        if poll is not None:
            poll.destroy(sub)
        else:
            node.destroy_subscription(sub)

    def sub_first(msg_type, names, cb, q, raw=False, keep_all=False):
        subs = {}

        def _wrap(m, chosen):
            if len(subs) > 1:
                for k in list(subs):
                    if k != chosen:
                        unsubscribe(subs.pop(k))
            cb(m)

        for nm in names:
            subs[nm] = subscribe(msg_type, nm, lambda m, _n=nm: _wrap(m, _n), q, raw=raw, keep_all=keep_all)
        return subs

    # Parsers
    lpos_parser = LocalPositionExtParser(px4m.VehicleLocalPosition)
    rc_parser = ManualControlExtParser(px4m.ManualControlSetpoint)
    vs_ver = int(getattr(px4m.VehicleStatus, "MESSAGE_VERSION", 0) or 0)

    def on_lpos(raw):
        tup = lpos_parser.unpack(raw)
        note_fc_ts(tup[0])
        t = now_s()
        with bridge.lock:
            executive.update_local_position(
                t,
                x=tup[6], y=tup[7], z=tup[8],
                vx=tup[10], vy=tup[11], vz=tup[12],
                heading=tup[17],
                xy_valid=tup[2], z_valid=tup[3], v_xy_valid=tup[4], v_z_valid=tup[5],
                dist_bottom=tup[16], dist_bottom_valid=tup[15],
                xy_reset_counter=tup[9], vxy_reset_counter=tup[13],
                z_reset_counter=tup[18], heading_reset_counter=tup[14],
            )

    def on_rc(raw):
        tup = rc_parser.unpack(raw)
        t = now_s()
        with bridge.lock:
            executive.update_rc(
                t, roll=tup[3], pitch=tup[4], yaw=tup[5], throttle=tup[6],
                valid=tup[1], aux=tup[7:13], sticks_moving=tup[13],
            )

    def on_status_raw(raw, is_v4=False):
        t = now_s()
        parsed = None
        if is_v4 and vs_ver != 4:
            parsed = parse_vehicle_status_v4_cdr(raw)
        else:
            try:
                m = deserialize_message(raw, px4m.VehicleStatus)
                parsed = {
                    "timestamp": int(getattr(m, "timestamp", 0) or 0),
                    "armed_time": int(getattr(m, "armed_time", 0) or 0),
                    "arming_state": int(m.arming_state),
                    "nav_wanted": int(getattr(m, "nav_state_user_intention", -1)),
                    "nav_state": int(m.nav_state),
                    "failsafe": bool(m.failsafe),
                    "system_id": int(getattr(m, "system_id", 1) or 1),
                    "pre_flight_checks_pass": bool(m.pre_flight_checks_pass),
                }
            except Exception:  # noqa: BLE001
                parsed = parse_vehicle_status_v4_cdr(raw)
        if parsed is not None:
            note_fc_ts(parsed.get("timestamp", 0))
            transport.set_target_system(parsed.get("system_id", 1))
            with bridge.lock:
                executive.update_status(
                    t, parsed["arming_state"], parsed["nav_state"],
                    failsafe=parsed["failsafe"],
                    pre_flight_checks_pass=parsed["pre_flight_checks_pass"],
                    armed_time=parsed.get("armed_time", 0), nav_wanted=parsed.get("nav_wanted"),
                )

    def on_ack_raw(raw):
        t = now_s()
        parsed = parse_command_ack_cdr(raw)
        if parsed is not None:
            with bridge.lock:
                executive.update_command_ack(t, parsed["command"], parsed["result"])

    def on_land_raw(raw):
        t = now_s()
        try:
            m = deserialize_message(raw, px4m.VehicleLandDetected)
            with bridge.lock:
                executive.update_land_detected(t, bool(m.landed), bool(m.ground_contact))
        except Exception:  # noqa: BLE001
            pass

    def on_bat_raw(raw):
        t = now_s()
        try:
            m = deserialize_message(raw, px4m.BatteryStatus)
            dm_raw = getattr(m, "discharged_mah", None)
            with bridge.lock:
                executive.update_battery(
                    t, voltage_v=float(m.voltage_v), remaining=float(m.remaining),
                    cell_count=int(m.cell_count), current_a=float(m.current_a),
                    connected=bool(m.connected), warning=int(m.warning),
                    discharged_mah=float(dm_raw) if dm_raw is not None else None,
                )
        except Exception:  # noqa: BLE001
            pass

    def on_obs_msg(m):
        t = now_s()
        if len(m.distances) >= OBS_NB:
            with bridge.lock:
                executive.update_obstacles(t, np.asarray(m.distances[:OBS_NB], dtype=np.uint16))

    # Subscribe to PX4 v1.17 & v1.18 topics
    sub_first(px4m.VehicleLocalPosition,
              ("/fmu/out/vehicle_local_position_v1", "/fmu/out/vehicle_local_position"),
              on_lpos, qos, raw=True, keep_all=False)
    subscribe(px4m.ManualControlSetpoint, "/fmu/out/manual_control_setpoint", on_rc, qos, raw=True, keep_all=False)
    subscribe(px4m.VehicleStatus, "/fmu/out/vehicle_status_v4",
              lambda r: on_status_raw(r, is_v4=True), qos, raw=True, keep_all=False)
    subscribe(px4m.VehicleStatus, "/fmu/out/vehicle_status_v1",
              lambda r: on_status_raw(r, is_v4=False), qos, raw=True, keep_all=False)
    subscribe(px4m.VehicleStatus, "/fmu/out/vehicle_status",
              lambda r: on_status_raw(r, is_v4=False), qos, raw=True, keep_all=False)
    sub_first(px4m.VehicleCommandAck,
              ("/fmu/out/vehicle_command_ack_v1", "/fmu/out/vehicle_command_ack"),
              on_ack_raw, qos, raw=True, keep_all=True)
    subscribe(px4m.VehicleLandDetected, "/fmu/out/vehicle_land_detected", on_land_raw, qos, raw=True, keep_all=False)
    sub_first(px4m.BatteryStatus,
              ("/fmu/out/battery_status_v1", "/fmu/out/battery_status"),
              on_bat_raw, qos, raw=True, keep_all=False)
    if args.obs_topic:
        subscribe(px4m.ObstacleDistance, "/fmu/in/obstacle_distance", on_obs_msg, qos, raw=False, keep_all=False)

    last_shm = {"vio_t": 0.0, "obs_t": 0.0, "pad_t": 0.0, "ir_tex_t": 0.0, "read_w": 0.0}

    def ingest_shm(t_now):
        """Read pos_supervisor (.vio_px4.json), obstacle_px4 (.obstacles.json), .pad_fix.json, and .ir_texture.json at ~10 Hz."""
        w = time.monotonic()
        if w - last_shm["read_w"] < 0.09:
            return
        last_shm["read_w"] = w
        ingest_shm_files(
            executive,
            args.vio_state,
            args.obs_state,
            t_now,
            last_shm,
            now_wall=time.time(),
            read_obs=(not args.obs_topic),
            pad_path=args.pad_state,
            ir_tex_path=args.ir_tex_state,
        )

    tick_hist = collections.deque(maxlen=int(max(1.0, args.rate) * 10))  # last ~10 s of tick wall times
    dec_log = {"f": None, "t_flush": 0.0, "end_state": "IDLE", "end_w": -1e9}
    if args.log:
        try:
            os.makedirs(args.log, exist_ok=True)
            dec_log["f"] = open(os.path.join(args.log, "offboard_%s.jsonl" % time.strftime("%Y%m%d_%H%M%S")),
                                "w", buffering=1 << 16)
        except OSError as e:
            print("offboard_node: no decision log (%s)" % e, flush=True)

    def log_tick(t, tick_ms):
        f = dec_log["f"]
        if f is None:
            return
        # Log while a task runs and for 5 s after it ends (flight #9 logged 1,400 idle lines after a cancel).
        if executive.state in ("IDLE", "PREFLIGHT_FAIL", "CANCELLED", "FAULT"):
            if dec_log.get("end_state") != executive.state:
                dec_log["end_state"] = executive.state
                dec_log["end_w"] = time.monotonic()
            if time.monotonic() - dec_log["end_w"] > 5.0:
                return
        else:
            dec_log["end_state"] = None
        lp = executive._lpos
        out = executive._last_cmd_out or {}
        ra = executive._last_rth_action or {}
        rm = ra.get("meta") or {}
        rec = {"t": round(t, 3), "w": round(time.time(), 3), "state": executive.state,
               "nav": executive._status.get("nav_state"), "phase": ra.get("phase"), "reason": ra.get("reason"),
               "vel": out.get("vel_ned"), "pos_sp": out.get("pos_ned"), "yawspeed": out.get("yawspeed"),
               "pos": [lp.get("x"), lp.get("y"), lp.get("z")], "yaw": lp.get("heading"),
               "depth_ok": executive._depth_lost_t is None,
               "home_d": executive.home_dist_m(), "min_obs": executive.min_obstacle_m(t),
               "vio_src": executive._vio.get("source"), "vio_q": executive._vio.get("vio_q"),
               "vio_n_feat": executive._vio.get("n_feat"),
               "yaw_mode": rm.get("yaw_mode"), "yaw_scale": rm.get("yaw_scale"),
               "pad_gate": executive._pad_gate_reason,
               "home_shift": rm.get("home_shift"), "home_pending": rm.get("home_pending"),
               "crumb": rm.get("crumb"), "detour": rm.get("detour"), "no_way_s": rm.get("no_way_s"),
               "tick_ms": round(tick_ms, 1), "plan_ms": rth_mod._WORKER.last_ms if rth_mod._WORKER else None,
               "dry_run": bool(cfg.dry_run)}
        try:
            f.write(json.dumps(rec, default=float) + "\n")
            if time.monotonic() - dec_log["t_flush"] > 5.0:
                f.flush()
                dec_log["t_flush"] = time.monotonic()
        except (OSError, ValueError, TypeError):
            pass

    idle_states = ("IDLE", "PREFLIGHT_FAIL", "CANCELLED", "FAULT")
    last_full = {"w": 0.0}

    def idle_skip(w):
        # Nothing to stream while idle: run the full tick (DDS drain, breadcrumbs, entry checks) at 5 Hz.
        # 20 Hz idle cost 19-23 % of a Nano core at load 8.6 (2026-12-19); breadcrumbs are 0.45 m apart.
        # An HTTP start moves the state out of idle, so the next 50 ms tick runs in full.
        return executive.state in idle_states and (w - last_full["w"]) < 0.2

    def tick():
        w0 = time.monotonic()
        if idle_skip(w0):
            return
        last_full["w"] = w0
        if poll is not None:
            poll.drain()
        t = now_s()
        if t <= 0.0:
            return
        with bridge.lock:
            ingest_shm(t)
            executive.tick(t)
            tick_ms = (time.monotonic() - w0) * 1e3
            tick_hist.append(tick_ms)
            log_tick(t, tick_ms)

    def write_state():
        with bridge.lock:
            st = executive.status(now_s())
            if tick_hist:
                th = sorted(tick_hist)
                st["node"] = {"tick_ms_p50": round(th[len(th) // 2], 1),
                              "tick_ms_p95": round(th[min(len(th) - 1, int(0.95 * len(th)))], 1),
                              "tick_ms_max": round(th[-1], 1),
                              "plan_ms_last": (round(rth_mod._WORKER.last_ms, 1)
                                               if (rth_mod._WORKER and rth_mod._WORKER.last_ms is not None) else None),
                              "async_plan": bool(rth_mod.RTH_DEFAULTS["async_plan"]),
                              "shadow_follow": bool(cfg.dry_run and cfg.dry_run_shadow_follow)}
        if args.state_file:
            write_status_atomic(args.state_file, st)
        if flight_file and time.monotonic() - flight_w["t"] >= 1.0:
            flight_w["t"] = time.monotonic()
            with bridge.lock:
                fl = executive.export_flight(now_s())
            if fl is not None:
                write_status_atomic(flight_file, fl)

    srv = start_ipc_server(bridge, host="127.0.0.1", port=args.http_port)
    print("offboard_node: started (dry_run=%s, rate=%.1f Hz, ipc=127.0.0.1:%d, state=%s)" % (
        cfg.dry_run, args.rate, args.http_port, args.state_file), flush=True)

    # tick() drains the PolledSubs itself; a separate 25 Hz drain timer only added rclpy executor wake-ups
    # (main thread 14.8 % of a Nano core idle with it, 2026-12-19).
    loop = LeanLoop(node) if poll is not None else node
    loop.create_timer(1.0 / args.rate, tick)
    loop.create_timer(0.20, write_state, clock=Clock(clock_type=ClockType.STEADY_TIME))

    try:
        if poll is not None:
            loop.spin()
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001
        # SIGTERM (vio_bench.sh cleanup, timeout) shuts the rclpy context down under spin(); Humble then
        # raises RCLError "context is not valid" instead of ExternalShutdownException (2026-12-19).
        if rclpy.ok():
            raise
    finally:
        if dec_log["f"] is not None:
            try:
                dec_log["f"].close()
            except OSError:
                pass
        srv.shutdown()
        if poll is not None:
            poll.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
