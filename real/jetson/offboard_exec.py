#!/usr/bin/env python3
"""Shared PX4 v1.18 Offboard Executive and safety supervisor for Waypoint Missions and RTH.

Pure-Python + NumPy core (Python 3.6-safe; zero ROS 2 / MAVLink runtime imports) so the exact
same safety state machine runs in:
  1. real/jetson/offboard_node.py  (ROS 2 Humble in drone-ros:vio on Jetson Nano / Jazzy on laptop)
  2. scripts/mission_test.py       (offline kinematic + fault-injection verification)
  3. scripts/mission_sitl_test.py  (PX4 v1.18 + Gazebo Harmonic SITL)

Why each default is what it is:
  dry_run=True           Shadow mode by default: never publishes /fmu/in/offboard_control_mode,
                         /fmu/in/trajectory_setpoint, or /fmu/in/vehicle_command until explicitly
                         opted in (real hardware safety gate).
  no auto-arm            VEHICLE_CMD_COMPONENT_ARM_DISARM (400) is forbidden here; the pilot always
                         arms and lifts off in Position/Takeoff mode before requesting autonomy.
  prestream_s=2.0 s      PX4 v1.18 offboard entry protocol (docs/rth-precision-land.md): stream
                         20 Hz position OffboardControlMode + current-pose TrajectorySetpoint for
                         2.0 s, then send VEHICLE_CMD_DO_SET_MODE (1, 6) and require both command
                         acceptance and nav_state == NAVIGATION_STATE_OFFBOARD (14) before moving.
  instant pilot takeover Any stick deflection (> stick_override_dz), stick rate >= man_override_spd
                         (1.0 stick travel/s in log148), sticks_moving flag, SB mode-switch change
                         (Takeoff 17 / Land 18), or unexpected nav_state != 14 immediately latches
                         CANCELLED, halts all Offboard streaming on that tick, and requires a fresh
                         explicit start request.
  swept_radius_m=0.40 m  Conservative T810 frame radius (rth_test.py); hard_stop_obs_m=0.65 m gives
                         an independent executive velocity shield (>= 0.25 m margin) even if a
                         higher-level controller requests motion toward a close or unknown sector.
  max_xy_vel_ms=0.85 m/s Safely inside Kakute H7 MPC_XY_VEL_MAX=1.0 m/s; max_z_up=0.50 m/s (< 0.7),
                         max_z_dn=0.30 m/s (= MPC_LAND_SPEED), max_yaw_rate=20 deg/s (OpenVINS margin).
  min_entry_v_cell=3.75  Flight console warns < 3.85 V/cell and fails < 3.70 V/cell; low_bat_rth
                         at 3.65 V/cell (debounced 2.0 s) triggers seamless Mission -> RTH handoff.
  state JSON in /dev/shm Atomic write to /dev/shm/drone_vio/.offboard.json (tmpfs RAM, never SD
                         card, avoiding the 37 s dirty-page stalls seen in log85).
"""
import collections
import json
import math
import os
import time

import numpy as np

# PX4 v1.18 VehicleStatus enums (verified against px4_v118_test/msg/versioned/VehicleStatus.msg)
ARMING_STATE_DISARMED = 1
ARMING_STATE_ARMED = 2

NAV_MANUAL = 0
NAV_ALTCTL = 1
NAV_POSCTL = 2
NAV_AUTO_MISSION = 3
NAV_AUTO_LOITER = 4
NAV_AUTO_RTL = 5
NAV_POSITION_SLOW = 6
NAV_OFFBOARD = 14
NAV_STAB = 15
NAV_AUTO_TAKEOFF = 17
NAV_AUTO_LAND = 18

NAV_NAMES = {
    NAV_MANUAL: "MANUAL",
    NAV_ALTCTL: "ALTCTL",
    NAV_POSCTL: "POSCTL",
    NAV_AUTO_MISSION: "AUTO_MISSION",
    NAV_AUTO_LOITER: "AUTO_LOITER",
    NAV_AUTO_RTL: "AUTO_RTL",
    NAV_POSITION_SLOW: "POS_SLOW",
    NAV_OFFBOARD: "OFFBOARD",
    NAV_STAB: "STAB",
    NAV_AUTO_TAKEOFF: "AUTO_TAKEOFF",
    NAV_AUTO_LAND: "AUTO_LAND",
}

# PX4 VehicleCommand & VehicleCommandAck enums
CMD_NAV_LAND = 21
CMD_DO_SET_MODE = 176
CMD_COMPONENT_ARM_DISARM = 400  # FORBIDDEN in OffboardExecutive

CMD_RESULT_ACCEPTED = 0
CMD_RESULT_TEMPORARILY_REJECTED = 1
CMD_RESULT_DENIED = 2
CMD_RESULT_UNSUPPORTED = 3
CMD_RESULT_FAILED = 4
CMD_RESULT_IN_PROGRESS = 5
CMD_RESULT_CANCELLED = 6

# PX4 custom main/sub modes for VEHICLE_CMD_DO_SET_MODE (param1=1, param2=main, param3=sub)
PX4_MODE_POSCTL = (1.0, 3.0, 0.0)
PX4_MODE_HOLD = (1.0, 4.0, 3.0)
PX4_MODE_LAND = (1.0, 4.0, 6.0)
PX4_MODE_OFFBOARD = (1.0, 6.0, 0.0)

# ObstacleDistance convention (obstacle_px4.py: 72 x 5 deg BODY_FRD, cm)
OBS_UNKNOWN = 65535
OBS_CLEAR = 65534
OBS_NB = 72
OBS_INC_DEG = 5.0

# Executive states
STATE_IDLE = "IDLE"
STATE_PREFLIGHT_FAIL = "PREFLIGHT_FAIL"
STATE_ENTERING = "ENTERING"
STATE_ACTIVE_MISSION = "ACTIVE_MISSION"
STATE_ACTIVE_RTH = "ACTIVE_RTH"
STATE_HOLDING = "HOLDING"
STATE_LANDING = "LANDING"
STATE_CANCELLED = "CANCELLED"
STATE_FAULT = "FAULT"

NAN = float("nan")


def wrap_pi(a):
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def _finite(*vals):
    for v in vals:
        if v is None:
            return False
        try:
            if not math.isfinite(float(v)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _valid_t(t):
    if t is None:
        return None
    try:
        tf = float(t)
        return tf if math.isfinite(tf) else None
    except (TypeError, ValueError):
        return None


def _age_ok(t, t_sample, max_age):
    if not _finite(t, t_sample, max_age):
        return False
    age = float(t) - float(t_sample)
    return -0.05 <= age <= float(max_age)


def make_home_record(n=0.0, e=0.0, d=0.0, yaw=0.0, h_ground=0.196, t_set=0.0, valid=False, source="none"):
    """Construct the shared HomeRecord dictionary."""
    return {
        "n": float(n),
        "e": float(e),
        "d": float(d),
        "yaw": float(wrap_pi(yaw)),
        "h_ground": float(h_ground),
        "t_set": float(t_set),
        "valid": bool(valid),
        "source": str(source),
    }


def make_action(
    mode="hold",
    vn=0.0,
    ve=0.0,
    vd=0.0,
    yaw_rate=0.0,
    pn=None,
    pe=None,
    pd=None,
    yaw=None,
    phase="idle",
    reason="",
    fallback=False,
    request_land=False,
    request_hold=False,
    request_rth=False,
    done=False,
    events=None,
    meta=None,
):
    """Construct a standardized controller action dictionary."""
    return {
        "mode": str(mode),
        "vn": float(vn) if vn is not None else NAN,
        "ve": float(ve) if ve is not None else NAN,
        "vd": float(vd) if vd is not None else NAN,
        "yaw_rate": float(yaw_rate) if yaw_rate is not None else NAN,
        "pn": float(pn) if pn is not None else None,
        "pe": float(pe) if pe is not None else None,
        "pd": float(pd) if pd is not None else None,
        "yaw": float(yaw) if yaw is not None else None,
        "phase": str(phase),
        "reason": str(reason or ""),
        "fallback": bool(fallback),
        "request_land": bool(request_land),
        "request_hold": bool(request_hold),
        "request_rth": bool(request_rth),
        "done": bool(done),
        "events": list(events) if events else [],
        "meta": dict(meta) if meta else {},
    }


class ExecConfig(object):
    """Centralized, JSON-serializable safety & timing parameters for OffboardExecutive."""

    DEFAULTS = {
        "dry_run": True,
        "rate_hz": 20.0,
        "prestream_s": 2.0,
        "mode_ack_timeout_s": 1.5,
        "require_cmd_ack": True,
        "land_mode_timeout_s": 1.5,
        # Entry & telemetry freshness
        "min_entry_agl_m": 0.40,
        "max_lpos_age_s": 0.50,
        "max_status_age_s": 2.0,
        "max_rc_age_s": 1.0,
        "max_obs_age_s": 1.0,
        "max_vio_age_s": 1.5,
        "max_rth_perc_age_s": 1.0,
        "max_bat_age_s": 3.0,
        "require_vio": True,
        "require_obs": True,
        "require_battery": True,
        "require_rc": True,
        "min_vio_quality": 50,
        "max_vio_lag_ms": 200.0,
        # Pilot sticks / SB mode switch (matched to Kakute H7 log13: MAN_DEADZONE=0.14, MAN_OVERRIDE_SPD=1.0)
        "stick_center_dz": 0.14,
        "stick_override_dz": 0.16,
        "man_override_spd": 1.0,
        "sb_aux_index": None,
        "sb_mid_tol": 0.35,
        # Battery thresholds (voltage-primary EMA: log13 BAT1_A_PER_V=19.8 under-reports current ~3x!)
        "min_entry_v_cell": 3.75,
        "min_entry_bat_rem": 0.20,
        "use_battery_rem_gate": False,
        "bat_ema_tau_s": 1.5,
        "low_bat_rth_v_cell": 3.60,
        "low_bat_rth_rem": 0.18,
        "crit_bat_land_v_cell": 3.50,
        "bat_debounce_s": 3.0,
        "max_mission_duration_s": 270.0,  # 4.5 min safe mission budget (log13 5.4 min -> 3.64 V/cell)
        # ESC thermal telemetry (telemetry-only by default: log13 AM32 2.22 EDT ADC/VREF drift showed
        # spurious 111 C + 21.8 V at 5.3 A/motor; opt-in gate only once calibrated sensor verified)
        "esc_thermal_gate_enabled": False,
        "require_esc": False,
        "max_esc_age_s": 3.0,
        "esc_warn_c": 90.0,
        "esc_entry_max_c": 95.0,
        "esc_rth_max_c": 105.0,
        "esc_debounce_s": 3.0,
        # VIO / EKF / FC health (log13/sess229: brief vio_q<50 dips ok while EKF+flow+lidar hold)
        "vio_drop_timeout_s": 5.0,
        "vio_loss_action": "hold",  # "hold" or "rth"
        "vio_degraded_speed_ms": 0.35,
        "max_ekf_reset_step_m": 0.30,
        "max_ekf_vel_reset_ms": 0.50,
        "ekf_reset_abort": True,
        "fc_loss_timeout_s": 2.0,
        # Geofence (cylinder centered on home)
        "geofence_radius_m": 15.0,
        "geofence_soft_margin_m": 0.50,
        "geofence_hard_margin_m": 0.60,
        "min_agl_m": 0.25,
        "max_agl_m": 3.0,
        "geofence_action": "rth",  # "rth" or "hold"
        # Independent obstacle safety shield (CP does NOT run in Offboard! Manual CP_DIST=1.20, CP_DELAY=0.25 s;
        # kept at 0.85 m < MissionNav's 0.95 m inflation so 2.2 m indoor corridors never deadlock, while RTH plans 1.20 m)
        "swept_radius_m": 0.40,
        "critical_obs_m": 0.75,
        "hard_stop_obs_m": 0.85,  # 0.40 m swept radius + 0.45 m minimum clearance
        "slowdown_obs_m": 1.60,
        "obs_delay_s": 0.25,
        "brake_accel_ms2": 1.20,  # conservative below MPC_ACC_HOR=1.5 m/s^2
        "block_unknown_sector": True,
        # Hard kinematic output clamps (matched to Kakute H7 PX4 v1.18 MPC limits)
        "max_xy_vel_ms": 0.85,
        "max_z_up_ms": 0.50,
        "max_z_dn_ms": 0.30,
        "max_yaw_rate_rads": math.radians(20.0),
        # Outbound safe breadcrumb recorder
        "breadcrumb_spacing_m": 0.45,
        "breadcrumb_min_clearance_m": 0.45,
        "breadcrumb_max_pts": 500,
        "breadcrumb_loop_prune_m": 0.45,
        # Ground rangefinder offset
        "h_ground_default_m": 0.196,
    }

    def __init__(self, **kwargs):
        for k, v in self.DEFAULTS.items():
            setattr(self, k, v)
        for k, v in kwargs.items():
            if k not in self.DEFAULTS:
                raise ValueError("Unknown ExecConfig parameter: %s" % k)
            setattr(self, k, v)

    def to_dict(self):
        return dict((k, getattr(self, k)) for k in self.DEFAULTS)

    @classmethod
    def from_dict(cls, d):
        return cls(**dict((k, v) for k, v in (d or {}).items() if k in cls.DEFAULTS))


class OffboardTransport(object):
    """Abstract transport for PX4 v1.18 Offboard outputs (DDS, MAVLink SITL, or Mock)."""

    def publish_offboard_control_mode(self, t_s, position, velocity, acceleration=False,
                                      attitude=False, body_rate=False):
        raise NotImplementedError

    def publish_trajectory_setpoint(self, t_s, pos_ned=None, vel_ned=None, acc_ned=None,
                                    yaw=None, yawspeed=None):
        raise NotImplementedError

    def publish_vehicle_command(self, t_s, command, param1=0.0, param2=0.0, param3=0.0,
                                param4=0.0, param5=0.0, param6=0.0, param7=0.0):
        raise NotImplementedError


class MockTransport(OffboardTransport):
    """In-memory transport for offline tests and shadow/dry-run verification."""

    def __init__(self):
        self.modes = []
        self.setpoints = []
        self.commands = []

    def clear(self):
        self.modes = []
        self.setpoints = []
        self.commands = []

    def publish_offboard_control_mode(self, t_s, position, velocity, acceleration=False,
                                      attitude=False, body_rate=False):
        self.modes.append({
            "t": float(t_s),
            "position": bool(position),
            "velocity": bool(velocity),
            "acceleration": bool(acceleration),
            "attitude": bool(attitude),
            "body_rate": bool(body_rate),
        })

    def publish_trajectory_setpoint(self, t_s, pos_ned=None, vel_ned=None, acc_ned=None,
                                    yaw=None, yawspeed=None):
        self.setpoints.append({
            "t": float(t_s),
            "pos_ned": tuple(float(x) for x in pos_ned) if pos_ned is not None else None,
            "vel_ned": tuple(float(x) for x in vel_ned) if vel_ned is not None else None,
            "acc_ned": tuple(float(x) for x in acc_ned) if acc_ned is not None else None,
            "yaw": float(yaw) if yaw is not None else None,
            "yawspeed": float(yawspeed) if yawspeed is not None else None,
        })

    def publish_vehicle_command(self, t_s, command, param1=0.0, param2=0.0, param3=0.0,
                                param4=0.0, param5=0.0, param6=0.0, param7=0.0):
        if int(command) == CMD_COMPONENT_ARM_DISARM:
            raise RuntimeError("SAFETY VIOLATION: OffboardExecutive must never send ARM/DISARM")
        self.commands.append({
            "t": float(t_s),
            "command": int(command),
            "params": (float(param1), float(param2), float(param3), float(param4),
                       float(param5), float(param6), float(param7)),
        })


class LegacyRthAdapter(object):
    """Wraps a real/jetson/rth.py Return instance that only exposes step(...) into step_exec(obs)."""

    def __init__(self, rth_obj):
        self.rth = rth_obj
        self._seen_events = 0

    def step_exec(self, obs):
        if hasattr(self.rth, "step_exec"):
            return self.rth.step_exec(obs)
        home = obs.get("home")
        pos = obs.get("pos_ned")
        home_vec = None
        if home and home.get("valid") and pos is not None and len(pos) >= 2:
            if _finite(home.get("n"), home.get("e"), pos[0], pos[1]):
                home_vec = np.array([float(home["n"]) - float(pos[0]), float(home["e"]) - float(pos[1])], dtype=float)
        fresh = (bool(obs.get("fresh", True))
                 and bool(obs.get("bins_fresh", True))
                 and bool(obs.get("h_valid", True)))
        cmd = self.rth.step(
            obs["t"],
            home_vec,
            obs["yaw"],
            obs["h"],
            obs["bins"],
            mapped=obs.get("mapped"),
            fix=obs.get("fix"),
            fresh=fresh,
            pilot=obs.get("pilot_override", False),
            overhead=obs.get("overhead_clear", False),
        )
        phase = getattr(self.rth, "phase", "hold")
        reason = getattr(self.rth, "reason", "")
        fallback = bool(getattr(self.rth, "fallback", False))
        all_ev = list(getattr(self.rth, "events", []))
        new_ev = all_ev[self._seen_events:]
        self._seen_events = len(all_ev)
        mode = "vel_ned"
        if phase == "land":
            mode = "land"
        elif phase == "hold":
            mode = "hold"
        elif phase == "cancel":
            mode = "cancel"
        return make_action(
            mode=mode,
            vn=float(cmd[0]),
            ve=float(cmd[1]),
            vd=float(cmd[2]),
            yaw_rate=float(cmd[3]),
            phase=phase,
            reason=reason,
            fallback=fallback,
            request_land=(phase == "land"),
            request_hold=(phase == "hold"),
            done=(phase in ("land", "cancel")),
            events=new_ev,
            meta={
                "landing_tier": getattr(self.rth, "_landing_tier", None),
                "detour_active": phase in ("side", "detour", "climb_over"),
                "home_dist_m": round(float(np.linalg.norm(home_vec)), 3) if home_vec is not None else None,
                "events": all_ev,
            },
        )


def adapt_controller(ctrl):
    """Return a controller guaranteed to expose step_exec(obs) -> action dict."""
    if ctrl is None:
        return None
    if hasattr(ctrl, "step_exec"):
        return ctrl
    return LegacyRthAdapter(ctrl)


def default_rth_factory(home, breadcrumbs=None, height_m=1.05, reason="", **kwargs):
    """Instantiate real/jetson/rth.py Return (with breadcrumbs anchored to home) and adapt it."""
    import inspect
    import rth as rth_mod

    cls = getattr(rth_mod, "Return")
    try:
        sig = inspect.signature(cls.__init__)
        params = sig.parameters
    except (ValueError, TypeError):
        params = {}
    init_kw = {"height": float(height_m)}
    if "breadcrumbs" in params and breadcrumbs is not None and not hasattr(cls, "set_breadcrumbs"):
        init_kw["breadcrumbs"] = list(breadcrumbs)
    for k, v in kwargs.items():
        if k in params:
            init_kw[k] = v
    obj = cls(float(home["yaw"]), **init_kw)
    if breadcrumbs is not None and hasattr(obj, "set_breadcrumbs"):
        home_ne = (float(home["n"]), float(home["e"])) if (home and home.get("valid")) else None
        obj.set_breadcrumbs(list(breadcrumbs), home_ne=home_ne)
    return adapt_controller(obj)


class BreadcrumbTrail(object):
    """Records obstacle-cleared outbound NED poses from home for safe indoor RTH retracing."""

    def __init__(self, spacing_m=0.45, min_clearance_m=0.45, swept_radius_m=0.40,
                 max_pts=500, loop_prune_m=0.45):
        self.spacing_m = float(spacing_m)
        self.min_clearance_m = float(min_clearance_m)
        self.swept_radius_m = float(swept_radius_m)
        self.max_pts = int(max_pts)
        self.loop_prune_m = float(loop_prune_m)
        self.points = []

    def reset(self, home=None):
        self.points = []
        if home is not None and home.get("valid"):
            self.points.append((float(home["n"]), float(home["e"])))

    def maybe_record(self, n, e, bins, home=None):
        """Append (n, e) if spaced >= spacing_m from last point and 360-deg clearance is safe."""
        if not _finite(n, e):
            return False
        if not self.points and home is not None and home.get("valid"):
            self.points.append((float(home["n"]), float(home["e"])))
        if bins is None or len(bins) != OBS_NB:
            return False
        b = np.asarray(bins, dtype=np.float64)
        # Unknown bins cannot establish clearance; require every known bin >= swept + clearance
        # and tolerate no unknown closer than safety threshold (unknown treated as 0 m).
        clear_m = np.where(b >= OBS_UNKNOWN - 0.5, 0.0, b * 0.01)
        min_raw_m = self.swept_radius_m + self.min_clearance_m
        if float(np.min(clear_m)) < min_raw_m:
            return False
        pt = (float(n), float(e))
        if not self.points:
            self.points.append(pt)
            return True
        last = self.points[-1]
        if math.hypot(pt[0] - last[0], pt[1] - last[1]) < self.spacing_m:
            return False
        # Safe loop pruning: if revisiting within loop_prune_m of an earlier safe breadcrumb
        # (inside its guaranteed obstacle-free clearance disk), prune the redundant loop.
        if self.loop_prune_m > 0.0 and len(self.points) >= 4:
            prune_r = min(self.loop_prune_m, self.min_clearance_m)
            for idx in range(len(self.points) - 3):
                pn, pe = self.points[idx]
                if math.hypot(pt[0] - pn, pt[1] - pe) <= prune_r:
                    self.points = self.points[:idx + 1]
                    break
        if len(self.points) >= self.max_pts:
            # Keep home (index 0) and downsample older tail minimally
            self.points = [self.points[0]] + self.points[2:]
        self.points.append(pt)
        return True

    def as_list(self):
        return list(self.points)


class OffboardExecutive(object):
    """Sole PX4 v1.18 Offboard controller, safety supervisor, and Mission <-> RTH arbiter."""

    def __init__(self, config=None, transport=None, rth_factory=None):
        self.cfg = config if isinstance(config, ExecConfig) else ExecConfig.from_dict(config)
        self.transport = transport if transport is not None else MockTransport()
        self.rth_factory = rth_factory if rth_factory is not None else default_rth_factory

        # Executive state machine
        self.state = STATE_IDLE
        self.active_mode = "none"  # "none" | "mission" | "rth"
        self.target_mode = "none"  # pending mode during ENTERING
        self.last_reason = ""
        self.cmd_seq = 0
        self.events = collections.deque(maxlen=64)

        # Active controllers
        self.mission_ctrl = None
        self.rth_ctrl = None
        self._last_mission_action = None
        self._last_rth_action = None
        self._last_rth_height = 1.05
        self._last_rth_use_bc = True

        # Entry / landing timers
        self._t_enter = None
        self._enter_pose = None  # (n, e, d, yaw)
        self._mode_cmd_sent_t = None
        self._mode_cmd_last_t = None
        self._mode_cmd_acked = False
        self._mode_cmd_rejected = None
        self._t_land_start = None
        self._t_land_cmd = None
        self._land_accepted = False
        self._land_cmd_rejected = None
        self._last_step_t = None
        self._pub_hist = collections.deque(maxlen=100)

        # Persistent home & outbound breadcrumbs
        self.home = make_home_record(h_ground=self.cfg.h_ground_default_m, valid=False, source="none")
        self.breadcrumbs = BreadcrumbTrail(
            spacing_m=self.cfg.breadcrumb_spacing_m,
            min_clearance_m=self.cfg.breadcrumb_min_clearance_m,
            swept_radius_m=self.cfg.swept_radius_m,
            max_pts=self.cfg.breadcrumb_max_pts,
            loop_prune_m=self.cfg.breadcrumb_loop_prune_m,
        )

        # Latest telemetry snapshots
        self._armed_prev = False
        self._airborne = False
        self._status = {"t": -1e9, "arming_state": ARMING_STATE_DISARMED, "nav_state": NAV_POSCTL,
                        "failsafe": False, "pre_flight_checks_pass": False}
        self._land = {"t": -1e9, "landed": True, "ground_contact": True}
        self._lpos = {
            "t": -1e9, "xy_valid": False, "z_valid": False, "v_xy_valid": False, "v_z_valid": False,
            "x": NAN, "y": NAN, "z": NAN, "vx": 0.0, "vy": 0.0, "vz": 0.0,
            "heading": 0.0, "heading_valid": False, "dist_bottom_valid": False, "dist_bottom": NAN,
            "xy_rst": None, "vxy_rst": None, "z_rst": None, "hdg_rst": None,
        }
        self._rc = {
            "t": -1e9, "valid": False, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0,
            "aux": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "sticks_moving": False,
        }
        self._prev_rc = None
        self._rc_rate_exceeded = False
        self._bat = {"t": -1e9, "connected": False, "voltage_v": NAN, "current_a": NAN,
                     "remaining": NAN, "cell_count": 0, "warning": 0, "v_cell": None, "v_cell_ema": None}
        self._esc = {"t": -1e9, "temps_c": [], "max_c": None, "edt_suspect": False}
        self._vio = {"t": -1e9, "quality": 0, "lag_ms": 999.0, "source": "none", "ekf_vel_suspect": False}
        self._att = {"t": -1e9, "roll": 0.0, "pitch": 0.0}
        self._obs = {"t": -1e9, "bins": None}
        self._mapped = None
        self._pad_fix = None
        self._overhead_clear = False
        self._rth_perc_t = None

        # Health monitor latch/debounce state
        self._pilot_override_flag = False
        self._ekf_reset_detected = False
        self._ekf_reset_step_m = 0.0
        self._low_bat_since = None
        self._crit_bat_since = None
        self._esc_hot_since = None
        self._esc_warned = False
        self._vio_bad_since = None
        self._vio_ok_since = None
        self._rth_paused_by_vio = False
        self._mission_start_t = None
        self._hold_pose = None
        self._mission_paused = False
        self._last_cmd_out = None

        # Precomputed obstacle unit vectors in body FRD (angles 0..355 deg CW)
        self._bin_angles = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)

    # ------------------------------------------------------------------
    # Telemetry ingestion (pure Python, no ROS imports)
    # ------------------------------------------------------------------

    def _log_event(self, t, msg):
        entry = "%.2f: %s" % (float(t), str(msg))
        self.events.append(entry)

    def update_status(self, t, arming_state, nav_state, failsafe=False, pre_flight_checks_pass=True):
        t = _valid_t(t)
        if t is None:
            return
        armed = (int(arming_state) == ARMING_STATE_ARMED)
        self._status = {
            "t": t,
            "arming_state": int(arming_state),
            "nav_state": int(nav_state),
            "failsafe": bool(failsafe),
            "pre_flight_checks_pass": bool(pre_flight_checks_pass),
        }
        if armed and not self._armed_prev:
            # Fresh arming transition: only reset/recapture home when actually landed (or home unset),
            # never allowing a rapid mid-air disarm+rearm glitch to wipe home/breadcrumbs!
            self._airborne = False
            self._ekf_reset_detected = False
            self._ekf_reset_step_m = 0.0
            if self._land["landed"] or not self.home["valid"]:
                self.home = make_home_record(h_ground=self.cfg.h_ground_default_m, valid=False, source="none")
                self.breadcrumbs.reset()
                self._try_capture_home(t, source="arming")
        elif not armed and self._armed_prev:
            self._airborne = False
            if self.state == STATE_LANDING:
                self.state = STATE_IDLE
                self.active_mode = "none"
                self.target_mode = "none"
                self.last_reason = "landed"
                self._clear_active_timers()
                self._log_event(t, "landing complete (disarmed) -> IDLE")
            elif self.state in (STATE_ENTERING, STATE_ACTIVE_MISSION, STATE_ACTIVE_RTH, STATE_HOLDING):
                # Latch cancel immediately on disarm so a rapid disarm->rearm between 20 Hz step()
                # ticks can never hide disarm from the safety state machine.
                self.cancel(t, reason="FC disarmed", pilot=True)
        self._armed_prev = armed

    def update_land_detected(self, t, landed, ground_contact=False):
        t = _valid_t(t)
        if t is None:
            return
        self._land = {"t": t, "landed": bool(landed), "ground_contact": bool(ground_contact)}
        armed = (self._status["arming_state"] == ARMING_STATE_ARMED)
        if armed and not landed:
            if not self._airborne:
                self._airborne = True
                if not self.home["valid"]:
                    self._try_capture_home(t, source="liftoff")
        elif not armed:
            self._airborne = False

    def update_local_position(
        self,
        t,
        x,
        y,
        z,
        vx,
        vy,
        vz,
        heading,
        xy_valid=True,
        z_valid=True,
        v_xy_valid=True,
        v_z_valid=True,
        dist_bottom=NAN,
        dist_bottom_valid=False,
        xy_reset_counter=0,
        vxy_reset_counter=0,
        z_reset_counter=0,
        heading_reset_counter=0,
    ):
        t = _valid_t(t)
        if t is None:
            return
        prev = self._lpos
        # Detect airborne EKF XY / Z / velocity / heading reset during active autonomy
        if prev["xy_rst"] is not None and _finite(prev["x"], prev["y"], x, y):
            xy_changed = int(xy_reset_counter) != prev["xy_rst"]
            vxy_changed = (prev["vxy_rst"] is not None and int(vxy_reset_counter) != prev["vxy_rst"])
            z_changed = (prev["z_rst"] is not None and int(z_reset_counter) != prev["z_rst"])
            hdg_changed = int(heading_reset_counter) != prev["hdg_rst"]
            step_m = math.hypot(float(x) - prev["x"], float(y) - prev["y"])
            z_step = abs(float(z) - prev["z"]) if _finite(z, prev["z"]) else 0.0
            v_step = math.hypot(float(vx) - prev["vx"], float(vy) - prev["vy"]) if _finite(vx, vy, prev["vx"], prev["vy"]) else 0.0
            if (xy_changed or vxy_changed or z_changed or hdg_changed) and self.state in (
                STATE_ENTERING, STATE_ACTIVE_MISSION, STATE_ACTIVE_RTH, STATE_HOLDING
            ):
                if (step_m > self.cfg.max_ekf_reset_step_m
                        or (z_changed and z_step > self.cfg.max_ekf_reset_step_m)
                        or (vxy_changed and v_step > self.cfg.max_ekf_vel_reset_ms)
                        or hdg_changed):
                    self._ekf_reset_detected = True
                    self._ekf_reset_step_m = max(self._ekf_reset_step_m, step_m, z_step if z_changed else 0.0)
                    self._log_event(t, "EKF reset detected (xy_rst=%d->%d, z_rst=%s->%d, vxy_rst=%s->%d, hdg_rst=%d->%d, step=%.2f m, dz=%.2f m, dv=%.2f m/s)" % (
                        prev["xy_rst"], int(xy_reset_counter), str(prev["z_rst"]), int(z_reset_counter),
                        str(prev["vxy_rst"]), int(vxy_reset_counter),
                        prev["hdg_rst"], int(heading_reset_counter), step_m, z_step, v_step))
            elif step_m > max(0.50, self.cfg.max_ekf_reset_step_m * 1.5) and (t - prev["t"]) < 0.25 and self.state in (
                STATE_ACTIVE_MISSION, STATE_ACTIVE_RTH
            ):
                self._ekf_reset_detected = True
                self._ekf_reset_step_m = max(self._ekf_reset_step_m, step_m)
                self._log_event(t, "EKF sudden position jump %.2f m detected" % step_m)

        hdg_ok = _finite(heading)
        self._lpos = {
            "t": t,
            "xy_valid": bool(xy_valid),
            "z_valid": bool(z_valid),
            "v_xy_valid": bool(v_xy_valid),
            "v_z_valid": bool(v_z_valid),
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "vx": float(vx),
            "vy": float(vy),
            "vz": float(vz),
            "heading": float(wrap_pi(heading)) if hdg_ok else NAN,
            "heading_valid": hdg_ok,
            "dist_bottom_valid": bool(dist_bottom_valid) and _finite(dist_bottom),
            "dist_bottom": float(dist_bottom) if _finite(dist_bottom) else NAN,
            "xy_rst": int(xy_reset_counter),
            "vxy_rst": int(vxy_reset_counter),
            "z_rst": int(z_reset_counter),
            "hdg_rst": int(heading_reset_counter),
        }
        armed = (self._status["arming_state"] == ARMING_STATE_ARMED)
        if armed and not self.home["valid"]:
            self._try_capture_home(t, source="liftoff" if self._airborne else "arming")
        h = self.current_agl()
        if armed and _finite(h) and h >= self.cfg.min_entry_agl_m:
            self._airborne = True
            if not self.home["valid"]:
                self._try_capture_home(t, source="liftoff")
        # Continuously record safe outbound breadcrumbs while airborne (manual or mission)
        if armed and self._airborne and xy_valid and _finite(x, y) and self.state != STATE_ACTIVE_RTH:
            if self._obs["bins"] is not None and _age_ok(t, self._obs["t"], self.cfg.max_obs_age_s):
                self.breadcrumbs.maybe_record(x, y, self._obs["bins"], home=self.home)

    def update_rc(self, t, roll, pitch, yaw, throttle, valid=True, aux=None, sticks_moving=False):
        t = _valid_t(t)
        if t is None:
            return
        axes = (float(roll), float(pitch), float(yaw), float(throttle))
        rate_trip = False
        if valid and not _finite(*axes):
            rate_trip = True
        elif self._prev_rc is not None and valid and self._prev_rc["valid"] and _finite(*self._prev_rc["axes"]):
            dt = t - self._prev_rc["t"]
            if 0.005 <= dt <= 0.5:
                prev_axes = self._prev_rc["axes"]
                max_rate = max(abs(a - b) / dt for a, b in zip(axes, prev_axes))
                if max_rate >= self.cfg.man_override_spd and max(abs(a) for a in axes) > self.cfg.stick_center_dz:
                    rate_trip = True
        if self.state in (STATE_ENTERING, STATE_ACTIVE_MISSION, STATE_ACTIVE_RTH, STATE_HOLDING, STATE_LANDING):
            if rate_trip:
                self._rc_rate_exceeded = True
        else:
            self._rc_rate_exceeded = rate_trip
        self._prev_rc = {"t": t, "valid": bool(valid), "axes": axes}
        aux_t = tuple(float(x) for x in aux[:6]) if aux is not None else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if len(aux_t) < 6:
            aux_t = aux_t + (0.0,) * (6 - len(aux_t))
        self._rc = {
            "t": t,
            "valid": bool(valid),
            "roll": axes[0],
            "pitch": axes[1],
            "yaw": axes[2],
            "throttle": axes[3],
            "aux": aux_t,
            "sticks_moving": bool(sticks_moving),
        }

    def update_battery(self, t, voltage_v, remaining, cell_count=0, current_a=NAN, connected=True, warning=0):
        t = _valid_t(t)
        if t is None:
            return
        v = float(voltage_v) if _finite(voltage_v) else NAN
        cc = int(cell_count) if cell_count else 0
        if cc <= 0 and math.isfinite(v) and v > 6.0:
            # Infer 3S/4S/6S from pack voltage only when cell_count is unset
            cc = max(1, int(round(v / 3.9)))
        v_cell = (v / float(cc)) if (cc > 0 and math.isfinite(v) and v > 0.0) else None
        prev_ema = self._bat.get("v_cell_ema")
        dt = max(0.0, min(t - self._bat["t"], 2.0)) if self._bat["t"] > -1e8 else 0.0
        if v_cell is None:
            v_ema = None
        elif prev_ema is None or dt <= 0.0 or self.cfg.bat_ema_tau_s <= 0.0:
            v_ema = v_cell
        else:
            alpha = 1.0 - math.exp(-dt / self.cfg.bat_ema_tau_s)
            v_ema = prev_ema + alpha * (v_cell - prev_ema)
        self._bat = {
            "t": t,
            "connected": bool(connected),
            "voltage_v": v,
            "current_a": float(current_a) if _finite(current_a) else NAN,
            "remaining": float(remaining) if _finite(remaining) else NAN,
            "cell_count": cc,
            "warning": int(warning),
            "v_cell": v_cell,
            "v_cell_ema": v_ema,
        }

    def update_esc(self, t, temps_c, edt_suspect=False):
        """Ingest per-motor ESC temperatures (deg C from /fmu/out/esc_status).

        Never uses ESC EDT voltage. When edt_suspect=True (AM32 v2.22 floating ADC drift flagged
        by pos_supervisor.py), thermal readings are still recorded for telemetry visibility but
        ignored by the opt-in thermal gate so drifted sensors never false-block or false-RTH.
        """
        t = _valid_t(t)
        if t is None:
            return
        valid = [float(c) for c in (temps_c or ()) if _finite(c) and -40.0 < float(c) < 250.0]
        self._esc = {
            "t": t,
            "temps_c": valid,
            "max_c": max(valid) if valid else None,
            "edt_suspect": bool(edt_suspect),
        }

    def _supervisor_ok(self, t):
        """Return True iff pos_supervisor pose source is fresh and healthy.

        In pos_supervisor.py, source='lidar' / 'lidar_r2' means active lidar ICP lock while
        OpenVINS quality ('q') can be 0 (--no-vio) or <50. By contrast, source='holdover' (both
        VIO and lidar lost; pure EKF dead-reckoning, quality=55), 'land' (frozen landing latch),
        and 'none' must NEVER pass as healthy external localization!
        """
        vo = self._vio
        if not _age_ok(t, vo["t"], self.cfg.max_vio_age_s) or vo["lag_ms"] > self.cfg.max_vio_lag_ms:
            return False
        if vo.get("ekf_vel_suspect"):
            return False
        src = str(vo.get("source") or "none").lower()
        if src in ("none", "holdover", "land"):
            return False
        if src in ("lidar", "lidar_r2"):
            return True
        return vo["quality"] >= self.cfg.min_vio_quality

    def update_attitude(self, t, roll, pitch):
        """Ingest FRD Euler roll/pitch (rad; roll + right-down, pitch + nose-up) for controllers."""
        t = _valid_t(t)
        if t is None:
            return
        if _finite(roll, pitch):
            self._att = {"t": t, "roll": float(roll), "pitch": float(pitch)}

    def update_vio(self, t, quality, lag_ms=0.0, source="vio", ekf_vel_suspect=False):
        t = _valid_t(t)
        if t is None:
            return
        try:
            q_val = int(float(quality)) if (quality is not None and _finite(quality)) else 0
        except (TypeError, ValueError):
            q_val = 0
        try:
            lag_val = float(lag_ms) if (lag_ms is not None and _finite(lag_ms)) else 999.0
        except (TypeError, ValueError):
            lag_val = 999.0
        self._vio = {
            "t": t,
            "quality": q_val,
            "lag_ms": lag_val,
            "source": str(source or "none"),
            "ekf_vel_suspect": bool(ekf_vel_suspect),
        }

    def update_obstacles(self, t, bins):
        t = _valid_t(t)
        if t is None:
            return
        if bins is not None and len(bins) == OBS_NB:
            try:
                arr = np.asarray(bins, dtype=np.float64)
            except (TypeError, ValueError):
                arr = np.full(OBS_NB, float(OBS_UNKNOWN), dtype=np.float64)
            bad = (~np.isfinite(arr)) | (arr < 0.0) | (arr >= float(OBS_UNKNOWN))
            clean = np.where(bad, float(OBS_UNKNOWN), np.clip(arr, 0.0, float(OBS_UNKNOWN)))
            self._obs = {"t": t, "bins": np.rint(clean).astype(np.uint16)}

    def update_rth_perception(self, mapped=None, pad_fix=None, overhead_clear=False, t=None):
        clean_mapped = None
        if mapped is not None:
            try:
                m0, m1 = float(mapped[0]), float(mapped[1])
                if math.isfinite(m0) and math.isfinite(m1):
                    clean_mapped = (m0, m1)
            except (TypeError, ValueError, IndexError):
                clean_mapped = None
        self._mapped = clean_mapped
        self._pad_fix = dict(pad_fix) if isinstance(pad_fix, dict) else None
        self._overhead_clear = bool(overhead_clear)
        if t is not None:
            self._rth_perc_t = _valid_t(t)
        else:
            self._rth_perc_t = None

    def update_command_ack(self, t, command, result):
        t = _valid_t(t)
        if t is None:
            return
        if int(command) == CMD_DO_SET_MODE:
            if self.state == STATE_ENTERING and self._mode_cmd_sent_t is not None:
                if int(result) == CMD_RESULT_ACCEPTED:
                    self._mode_cmd_acked = True
                    self._log_event(t, "DO_SET_MODE Offboard ACK accepted")
                else:
                    self._mode_cmd_rejected = int(result)
                    self._log_event(t, "DO_SET_MODE Offboard ACK rejected (result=%d)" % int(result))
            elif self.state == STATE_LANDING and self._t_land_start is not None:
                if int(result) != CMD_RESULT_ACCEPTED:
                    self._land_cmd_rejected = int(result)
                    self._log_event(t, "DO_SET_MODE Auto.Land ACK rejected (result=%d)" % int(result))

    # ------------------------------------------------------------------
    # Home management & readiness checklist
    # ------------------------------------------------------------------

    def _try_capture_home(self, t, source="arming"):
        lp = self._lpos
        if not (lp["xy_valid"] and lp["z_valid"] and _finite(lp["x"], lp["y"], lp["z"], lp["heading"])):
            return False
        h_g = lp["dist_bottom"] if (lp["dist_bottom_valid"] and lp["dist_bottom"] < 0.6) else self.cfg.h_ground_default_m
        self.home = make_home_record(
            n=lp["x"], e=lp["y"], d=lp["z"], yaw=lp["heading"],
            h_ground=h_g, t_set=t, valid=True, source=source,
        )
        self.breadcrumbs.reset(self.home)
        self._log_event(t, "home captured (%s): N=%.2f E=%.2f D=%.2f yaw=%.1f deg" % (
            source, lp["x"], lp["y"], lp["z"], math.degrees(lp["heading"])))
        return True

    def set_home(self, t, n=None, e=None, d=None, yaw=None):
        """Explicit operator command to set home (to current EKF pose if coords omitted)."""
        t = _valid_t(t)
        if t is None:
            return False, "cannot set home: non-finite timestamp"
        self.cmd_seq += 1
        lp = self._lpos
        if n is None or e is None:
            if not (lp["xy_valid"] and lp["z_valid"] and _finite(lp["x"], lp["y"], lp["z"])):
                return False, "cannot set home: local position invalid"
            n_v, e_v, d_v = float(lp["x"]), float(lp["y"]), float(lp["z"])
            try:
                yaw_v = float(lp["heading"]) if yaw is None else float(yaw)
            except (TypeError, ValueError):
                return False, "cannot set home: invalid yaw"
        else:
            try:
                n_v, e_v = float(n), float(e)
                if d is None:
                    d_v = float(lp["z"]) if _finite(lp["z"]) else 0.0
                else:
                    d_v = float(d)
                yaw_v = float(lp["heading"]) if yaw is None else float(yaw)
            except (TypeError, ValueError):
                return False, "cannot set home: non-numeric coordinates"
        if not _finite(n_v, e_v, d_v, yaw_v):
            return False, "cannot set home: non-finite coordinates"
        h_g = lp["dist_bottom"] if (lp["dist_bottom_valid"] and lp["dist_bottom"] < 0.6) else self.cfg.h_ground_default_m
        self.home = make_home_record(n=n_v, e=e_v, d=d_v, yaw=yaw_v, h_ground=h_g, t_set=t, valid=True, source="manual")
        self.breadcrumbs.reset(self.home)
        self._log_event(t, "home set manually: N=%.2f E=%.2f" % (n_v, e_v))
        return True, "home set to N=%.2f E=%.2f" % (n_v, e_v)

    def current_agl(self):
        """Height above ground in metres: rangefinder preferred, fallback to EKF -(z - home.d) + h_ground."""
        lp = self._lpos
        if lp["dist_bottom_valid"] and _finite(lp["dist_bottom"]) and lp["dist_bottom"] > 0.0:
            return float(lp["dist_bottom"])
        if lp["z_valid"] and _finite(lp["z"]) and self.home["valid"]:
            return max(0.0, -(lp["z"] - self.home["d"]) + self.home["h_ground"])
        return NAN

    def min_obstacle_m(self, t):
        if self._obs["bins"] is None or not _age_ok(t, self._obs["t"], self.cfg.max_obs_age_s):
            return None
        b = self._obs["bins"]
        known = b[b < OBS_UNKNOWN]
        if len(known) == 0:
            return None
        return float(np.min(known)) * 0.01

    def home_dist_m(self):
        lp = self._lpos
        if not self.home["valid"] or not _finite(lp["x"], lp["y"]):
            return None
        return math.hypot(lp["x"] - self.home["n"], lp["y"] - self.home["e"])

    def _sticks_centered(self, t):
        if not self.cfg.require_rc:
            return True, ""
        rc = self._rc
        if not rc["valid"] or not _age_ok(t, rc["t"], self.cfg.max_rc_age_s):
            return False, "RC telemetry stale or invalid"
        if rc["sticks_moving"]:
            return False, "pilot sticks moving"
        dz = self.cfg.stick_center_dz
        for name in ("roll", "pitch", "yaw", "throttle"):
            val = rc[name]
            if not _finite(val) or abs(val) > dz:
                return False, "stick %s=%s not centered (dz=%.2f)" % (name, val, dz)
        return True, ""

    def _sb_in_middle(self, t):
        if self._status["nav_state"] != NAV_POSCTL:
            return False, "FC mode is %s (need POSCTL / SB middle)" % NAV_NAMES.get(
                self._status["nav_state"], str(self._status["nav_state"]))
        if self.cfg.sb_aux_index is not None and self.cfg.require_rc:
            idx = int(self.cfg.sb_aux_index) - 1
            if 0 <= idx < 6:
                val = self._rc["aux"][idx]
                if not _finite(val) or abs(val) > self.cfg.sb_mid_tol:
                    return False, "SB aux%d=%s not middle" % (idx + 1, val)
        return True, ""

    def check_entry_ready(self, t, allow_active_offboard_handoff=False):
        """Evaluate full pre-entry safety checklist. Returns {'ok': bool, 'checks': dict, 'failures': list}."""
        t = _valid_t(t)
        if t is None:
            return {"ok": False, "checks": {}, "failures": ["timestamp: non-finite"]}
        checks = {}
        failures = []

        def rec(name, ok, msg):
            checks[name] = bool(ok)
            if not ok:
                failures.append("%s: %s" % (name, msg))

        # 1. Airborne & armed & status fresh
        st = self._status
        st_fresh = _age_ok(t, st["t"], self.cfg.max_status_age_s)
        armed = st_fresh and (st["arming_state"] == ARMING_STATE_ARMED)
        h = self.current_agl()
        airborne = armed and (not self._land["landed"]) and _finite(h) and (h >= self.cfg.min_entry_agl_m)
        rec("airborne", airborne,
            "status stale" if not st_fresh else (
                "FC disarmed" if not armed else (
                    "still landed / AGL %.2f m < %.2f m" % (h if _finite(h) else -1.0, self.cfg.min_entry_agl_m))))

        # 2. Position mode with SB middle (or active Offboard / dry-run POSCTL for Mission -> RTH handoff)
        expected_active_nav = NAV_POSCTL if self.cfg.dry_run else NAV_OFFBOARD
        if allow_active_offboard_handoff and st["nav_state"] == expected_active_nav and self.state == STATE_ACTIVE_MISSION:
            rec("posctl_sb_mid", True, "")
        else:
            ok_sb, msg_sb = self._sb_in_middle(t)
            rec("posctl_sb_mid", ok_sb and (not st["failsafe"]),
                "FC failsafe active" if st["failsafe"] else msg_sb)

        # 3. Local position valid & fresh
        lp = self._lpos
        lp_ok = (_age_ok(t, lp["t"], self.cfg.max_lpos_age_s) and lp["xy_valid"] and lp["z_valid"]
                 and lp["v_xy_valid"] and _finite(lp["x"], lp["y"], lp["z"], lp["vx"], lp["vy"], lp["vz"], lp["heading"]))
        rec("local_pos_valid", lp_ok, "local position invalid or stale (age=%.2f s)" % (t - lp["t"]))

        # 4. VIO / pos_supervisor quality & lag (source=='lidar' healthy without OpenVINS q>=50)
        if self.cfg.require_vio:
            vo = self._vio
            vo_age = t - vo["t"]
            vo_ok = self._supervisor_ok(t)
            rec("vio_ok", vo_ok, "q=%d src=%s lag=%.0f ms age=%.2f s" % (
                vo["quality"], vo["source"], vo["lag_ms"], vo_age))
        else:
            rec("vio_ok", True, "")

        # 5. Obstacles fresh
        if self.cfg.require_obs:
            obs_age = t - self._obs["t"]
            obs_ok = (self._obs["bins"] is not None and _age_ok(t, self._obs["t"], self.cfg.max_obs_age_s))
            rec("obs_fresh", obs_ok, "obstacle bins missing or stale (age=%.2f s)" % obs_age)
        else:
            rec("obs_fresh", True, "")

        # 6. Battery above reserve (voltage-primary: BAT1_A_PER_V can under-report remaining ~3x)
        if self.cfg.require_battery:
            bt = self._bat
            bt_age = t - bt["t"]
            vc = bt["v_cell_ema"] if bt.get("v_cell_ema") is not None else bt["v_cell"]
            rem = bt["remaining"]
            rem_ok = (not self.cfg.use_battery_rem_gate) or (not math.isfinite(rem)) or (rem >= self.cfg.min_entry_bat_rem)
            bt_ok = (_age_ok(t, bt["t"], self.cfg.max_bat_age_s) and bt["connected"]
                     and vc is not None and vc >= self.cfg.min_entry_v_cell
                     and rem_ok and bt["warning"] < 2)
            rec("battery_ok", bt_ok, "v_cell=%s rem=%s warn=%d age=%.2f s" % (
                ("%.2fV" % vc) if vc is not None else "None",
                ("%.0f%%" % (rem * 100)) if math.isfinite(rem) else "?",
                bt["warning"], bt_age))
        else:
            rec("battery_ok", True, "")

        # 6b. ESC temperature gate (telemetry-only by default; opt-in via esc_thermal_gate_enabled=True;
        # ignores AM32 edt_suspect drifted readings so faulty ESC ADC never false-blocks)
        esc = self._esc
        esc_fresh = (esc["max_c"] is not None and _age_ok(t, esc["t"], self.cfg.max_esc_age_s))
        if self.cfg.esc_thermal_gate_enabled:
            if esc_fresh and not esc.get("edt_suspect"):
                esc_ok = esc["max_c"] < self.cfg.esc_entry_max_c
                rec("esc_temp_ok", esc_ok, "esc_max=%.1f C (>= %.1f C entry limit)" % (
                    esc["max_c"], self.cfg.esc_entry_max_c))
            elif esc_fresh and esc.get("edt_suspect"):
                rec("esc_temp_ok", True, "")
            elif self.cfg.require_esc:
                rec("esc_temp_ok", False, "ESC temperature telemetry missing/stale")
            else:
                rec("esc_temp_ok", True, "")
        else:
            rec("esc_temp_ok", True, "")

        # 7. Home recorded
        h_ok = bool(self.home["valid"] and _finite(self.home["n"], self.home["e"], self.home["d"], self.home["yaw"]))
        rec("home_valid", h_ok, "home position not captured")

        # 8. Pilot sticks centered
        st_ok, st_msg = self._sticks_centered(t)
        rec("sticks_centered", st_ok, st_msg)

        # 9. No critical obstacle breach
        min_obs = self.min_obstacle_m(t)
        if self.cfg.require_obs:
            obs_clear = (min_obs is not None and min_obs >= self.cfg.critical_obs_m)
            rec("no_critical_obstacle", obs_clear,
                "nearest obstacle %s < %.2f m" % (
                    ("%.2f m" % min_obs) if min_obs is not None else "unknown", self.cfg.critical_obs_m))
        else:
            rec("no_critical_obstacle", True, "")

        # 10. Inside geofence
        hd = self.home_dist_m()
        gf_ok = (hd is not None and hd <= self.cfg.geofence_radius_m
                 and _finite(h) and self.cfg.min_agl_m <= h <= self.cfg.max_agl_m)
        rec("geofence_ok", gf_ok, "home_dist=%s (max %.1f m), agl=%s ([%.2f, %.2f] m)" % (
            ("%.2f m" % hd) if hd is not None else "?", self.cfg.geofence_radius_m,
            ("%.2f m" % h) if _finite(h) else "?", self.cfg.min_agl_m, self.cfg.max_agl_m))

        return {"ok": len(failures) == 0, "checks": checks, "failures": failures}

    # ------------------------------------------------------------------
    # Explicit commands (start mission / pause / resume / cancel / RTH)
    # ------------------------------------------------------------------

    def start_mission(self, t, controller):
        """Validate entry checklist and begin 2.0 s Offboard pre-stream for a mission controller."""
        t = _valid_t(t)
        if t is None:
            return False, "invalid timestamp"
        self.cmd_seq += 1
        if controller is None:
            return False, "no mission controller supplied"
        ready = self.check_entry_ready(t, allow_active_offboard_handoff=False)
        if not ready["ok"]:
            self.state = STATE_PREFLIGHT_FAIL
            self.last_reason = "; ".join(ready["failures"])
            self._log_event(t, "mission entry rejected: %s" % self.last_reason)
            return False, self.last_reason

        self.mission_ctrl = adapt_controller(controller)
        self.rth_ctrl = None
        self._last_mission_action = None
        self._pilot_override_flag = False
        self._rc_rate_exceeded = False
        self._ekf_reset_detected = False
        self._mission_paused = False
        self._rth_paused_by_vio = False
        self._vio_ok_since = None
        self._begin_entering(t, target_mode="mission")
        return True, "entering Offboard for mission (%.1f s pre-stream%s)" % (
            self.cfg.prestream_s, ", DRY-RUN" if self.cfg.dry_run else "")

    def start_rth(self, t, rth_controller=None, height_m=1.05, use_breadcrumbs=True, reason="operator_rth"):
        """Start RTH from Position mode (2.0 s pre-stream) OR seamlessly from an active Mission."""
        t = _valid_t(t)
        if t is None:
            return False, "invalid timestamp"
        self.cmd_seq += 1
        try:
            h_req = float(height_m)
        except (TypeError, ValueError):
            return False, "invalid RTH height_m: non-numeric"
        if not math.isfinite(h_req) or not (self.cfg.min_agl_m <= h_req <= self.cfg.max_agl_m):
            return False, "invalid RTH height_m=%.3f outside [%.2f, %.2f] m" % (
                h_req, self.cfg.min_agl_m, self.cfg.max_agl_m)
        self._last_rth_height = h_req
        self._last_rth_use_bc = bool(use_breadcrumbs)
        expected_active_nav = NAV_POSCTL if self.cfg.dry_run else NAV_OFFBOARD
        in_active_mission = (self.state in (STATE_ACTIVE_MISSION, STATE_HOLDING)
                             and self._status["nav_state"] == expected_active_nav)

        if in_active_mission:
            # Seamless Mission -> RTH handoff without dropping Offboard!
            if not (self.home["valid"] and self._lpos["xy_valid"] and self._lpos["z_valid"]):
                self.last_reason = "RTH handoff failed: home or local position invalid"
                self._enter_hold(t, self.last_reason)
                return False, self.last_reason
            bc = self.breadcrumbs.as_list() if use_breadcrumbs else None
            self.rth_ctrl = adapt_controller(rth_controller) if rth_controller is not None else self.rth_factory(
                self.home, breadcrumbs=bc, height_m=h_req, reason=reason)
            self.state = STATE_ACTIVE_RTH
            self.active_mode = "rth"
            self.target_mode = "rth"
            self.last_reason = str(reason)
            self._mission_paused = False
            self._rc_rate_exceeded = False
            self._ekf_reset_detected = False
            self._ekf_reset_step_m = 0.0
            # Reset VIO timers so vio_loss_rth gets a fresh grace window instead of self-killing on +0.05 s
            self._vio_bad_since = None
            self._vio_ok_since = None
            self._rth_paused_by_vio = False
            self._log_event(t, "seamless handoff -> ACTIVE_RTH (%s, %d breadcrumbs)" % (
                reason, len(bc) if bc else 0))
            return True, "switched directly to RTH (%s)" % reason

        ready = self.check_entry_ready(t, allow_active_offboard_handoff=False)
        # Allow operator RTH even when battery is below mission reserve or ESCs are hot (RTH is the safe escape!)
        if not ready["ok"]:
            blocking = [f for f in ready["failures"]
                        if not f.startswith(("battery_ok:", "esc_temp_ok:"))]
            vc = self._bat.get("v_cell_ema") if self._bat.get("v_cell_ema") is not None else self._bat.get("v_cell")
            bat_usable = (not self.cfg.require_battery or (
                self._bat["connected"] and vc is not None
                and vc >= self.cfg.crit_bat_land_v_cell))
            if blocking or not bat_usable:
                self.state = STATE_PREFLIGHT_FAIL
                self.last_reason = "; ".join(ready["failures"])
                self._log_event(t, "RTH entry rejected: %s" % self.last_reason)
                return False, self.last_reason

        bc = self.breadcrumbs.as_list() if use_breadcrumbs else None
        self.rth_ctrl = adapt_controller(rth_controller) if rth_controller is not None else self.rth_factory(
            self.home, breadcrumbs=bc, height_m=h_req, reason=reason)
        self._last_rth_action = None
        self._pilot_override_flag = False
        self._rc_rate_exceeded = False
        self._ekf_reset_detected = False
        self._vio_bad_since = None
        self._vio_ok_since = None
        self._rth_paused_by_vio = False
        self._begin_entering(t, target_mode="rth")
        self.last_reason = str(reason)
        return True, "entering Offboard for RTH (%.1f s pre-stream, %d breadcrumbs%s)" % (
            self.cfg.prestream_s, len(bc) if bc else 0, ", DRY-RUN" if self.cfg.dry_run else "")

    def pause_mission(self, t):
        t = _valid_t(t)
        if t is None:
            return False, "invalid timestamp"
        self.cmd_seq += 1
        if self.state != STATE_ACTIVE_MISSION:
            return False, "cannot pause in state %s" % self.state
        self._mission_paused = True
        self._enter_hold(t, "operator paused mission")
        return True, "mission paused (holding pose)"

    def resume_mission(self, t):
        t = _valid_t(t)
        if t is None:
            return False, "invalid timestamp"
        self.cmd_seq += 1
        if self.state != STATE_HOLDING or not self._mission_paused or self.mission_ctrl is None:
            return False, "no paused mission to resume (state=%s)" % self.state
        expected_active_nav = NAV_POSCTL if self.cfg.dry_run else NAV_OFFBOARD
        if self._status["nav_state"] != expected_active_nav:
            return False, "FC left Offboard; fresh mission start required"
        if self._pilot_override_flag:
            return False, "pilot override latched; fresh mission start required"
        self._mission_paused = False
        self.state = STATE_ACTIVE_MISSION
        self.active_mode = "mission"
        self.last_reason = "resumed"
        self._log_event(t, "mission resumed")
        return True, "mission resumed"

    def _clear_active_timers(self):
        self._mission_paused = False
        self._rth_paused_by_vio = False
        self._vio_ok_since = None
        self._t_enter = None
        self._mode_cmd_sent_t = None
        self._mode_cmd_last_t = None
        self._mode_cmd_acked = False
        self._mode_cmd_rejected = None
        self._t_land_start = None
        self._t_land_cmd = None
        self._land_accepted = False
        self._land_cmd_rejected = None
        self._rc_rate_exceeded = False

    def cancel(self, t, reason="operator_cancel", pilot=False):
        """Immediately cancel autonomy, stop Offboard streaming, and latch CANCELLED."""
        t = _valid_t(t)
        if t is None:
            t = self._last_step_t if _valid_t(self._last_step_t) is not None else 0.0
        self.cmd_seq += 1
        was_active = self.state in (STATE_ENTERING, STATE_ACTIVE_MISSION, STATE_ACTIVE_RTH, STATE_HOLDING, STATE_LANDING)
        self.state = STATE_CANCELLED
        self.active_mode = "none"
        self.target_mode = "none"
        self.last_reason = str(reason)
        self._clear_active_timers()
        if pilot:
            self._pilot_override_flag = True
        # Notify controllers so they latch 'cancel'
        obs = self._build_obs(t, 0.0, pilot_override=True)
        for ctrl in (self.mission_ctrl, self.rth_ctrl):
            if ctrl is not None:
                try:
                    ctrl.step_exec(obs)
                except Exception:  # noqa: BLE001
                    pass
        if was_active or pilot:
            self._log_event(t, "CANCELLED (%s)" % reason)
        return True, "cancelled (%s)" % reason

    def _begin_entering(self, t, target_mode):
        lp = self._lpos
        self.state = STATE_ENTERING
        self.active_mode = "none"
        self.target_mode = target_mode
        self._t_enter = t
        self._enter_pose = (lp["x"], lp["y"], lp["z"], lp["heading"])
        self._mode_cmd_sent_t = None
        self._mode_cmd_last_t = None
        self._mode_cmd_acked = False
        self._mode_cmd_rejected = None
        self._low_bat_since = None
        self._crit_bat_since = None
        self._vio_bad_since = None
        self._log_event(t, "ENTERING Offboard (%s): pre-streaming current pose for %.1f s" % (
            target_mode, self.cfg.prestream_s))

    def _enter_hold(self, t, reason):
        lp = self._lpos
        self.state = STATE_HOLDING
        self.last_reason = str(reason)
        if _finite(lp["x"], lp["y"], lp["z"], lp["heading"]):
            self._hold_pose = (lp["x"], lp["y"], lp["z"], lp["heading"])
        self._log_event(t, "HOLDING: %s" % reason)

    # ------------------------------------------------------------------
    # Safety checks during active flight
    # ------------------------------------------------------------------

    def _check_pilot_override(self, t):
        """Return override reason string if pilot took over or FC exited expected mode, else None."""
        st = self._status
        if st["arming_state"] != ARMING_STATE_ARMED:
            return "FC disarmed"
        if self.cfg.require_rc and self._rc["valid"] and _age_ok(t, self._rc["t"], self.cfg.max_rc_age_s):
            if self._rc["sticks_moving"]:
                return "pilot_override: sticks_moving flag"
            if self._rc_rate_exceeded:
                return "pilot_override: fast stick rate >= %.1f/s" % self.cfg.man_override_spd
            dz = self.cfg.stick_override_dz
            for name in ("roll", "pitch", "yaw", "throttle"):
                val = self._rc[name]
                if not _finite(val) or abs(val) > dz:
                    return "pilot_override: stick %s=%s (> %.2f)" % (name, val, dz)
            if self.cfg.sb_aux_index is not None:
                idx = int(self.cfg.sb_aux_index) - 1
                if 0 <= idx < 6:
                    aval = self._rc["aux"][idx]
                    if not _finite(aval) or abs(aval) > self.cfg.sb_mid_tol:
                        return "pilot_override: SB switch moved out of middle"

        nav = st["nav_state"]
        if self.state == STATE_ENTERING:
            if nav not in (NAV_POSCTL, NAV_OFFBOARD):
                return "pilot_override: mode changed to %s during entry" % NAV_NAMES.get(nav, str(nav))
        elif self.state == STATE_LANDING:
            expected_nav = NAV_POSCTL if self.cfg.dry_run else NAV_OFFBOARD
            if self._land_accepted:
                if nav != NAV_AUTO_LAND:
                    return "pilot_override: mode left AUTO_LAND -> %s" % NAV_NAMES.get(nav, str(nav))
            elif nav not in (expected_nav, NAV_AUTO_LAND):
                return "pilot_override: mode changed to %s during landing" % NAV_NAMES.get(nav, str(nav))
        elif self.state in (STATE_ACTIVE_MISSION, STATE_ACTIVE_RTH, STATE_HOLDING):
            expected_nav = NAV_POSCTL if self.cfg.dry_run else NAV_OFFBOARD
            if nav != expected_nav:
                return "pilot_override: mode changed %s -> %s" % (
                    NAV_NAMES.get(expected_nav, str(expected_nav)), NAV_NAMES.get(nav, str(nav)))
        return None

    def _apply_safety_shield(self, t, vn, ve, vd, yaw_rate, allow_low_descent=False):
        """Independent executive velocity clamp: obstacle hard-stop, geofence, and MPC limits."""
        # NaN guard
        if not _finite(vn, ve, vd, yaw_rate):
            return 0.0, 0.0, 0.0, 0.0, ["non-finite setpoint zeroed"]
        notes = []
        v_xy = np.array([float(vn), float(ve)], dtype=np.float64)
        speed = float(np.linalg.norm(v_xy))
        yaw = self._lpos["heading"]

        # 1. Obstacle proximity shield
        if self.cfg.require_obs:
            if self._obs["bins"] is None or not _age_ok(t, self._obs["t"], self.cfg.max_obs_age_s):
                v_xy[:] = 0.0
                notes.append("obs_stale_stop")
            elif speed > 1e-4:
                bins = self._obs["bins"]
                angles = yaw + self._bin_angles
                dirs = np.column_stack((np.cos(angles), np.sin(angles)))
                v_hat = v_xy / speed
                along = dirs.dot(v_hat)

                # Unknown sector ahead guard
                if self.cfg.block_unknown_sector:
                    unk_ahead = (bins >= OBS_UNKNOWN) & (along > 0.92)
                    if np.any(unk_ahead):
                        v_xy[:] = 0.0
                        speed = 0.0
                        notes.append("obs_unknown_ahead_stop")

                if speed > 1e-4:
                    clear_m = np.where(bins >= OBS_UNKNOWN, np.inf, bins.astype(np.float64) * 0.01)
                    # Physics-based kinematic braking shield: v_max(room) = sqrt((a*tau)^2 + 2*a*room) - a*tau
                    # Guarantees stopping before hard_stop_obs_m under CP_DELAY=0.25 s and MPC_ACC_HOR braking.
                    idx_near = np.flatnonzero((along > 0.05) & (clear_m < self.cfg.slowdown_obs_m))
                    if len(idx_near) > 0:
                        a_b = max(0.2, float(self.cfg.brake_accel_ms2))
                        tau = max(0.0, float(self.cfg.obs_delay_s))
                        a_tau = a_b * tau
                        max_allowed = speed
                        for k in idx_near:
                            room = (clear_m[k] - self.cfg.hard_stop_obs_m) / float(along[k])
                            if room <= 0.0:
                                max_allowed = 0.0
                                break
                            v_brake = math.sqrt(a_tau * a_tau + 2.0 * a_b * room) - a_tau
                            max_allowed = min(max_allowed, max(0.0, v_brake))
                        if max_allowed < speed:
                            v_xy = v_hat * max_allowed
                            speed = max_allowed
                            if max_allowed <= 1e-4:
                                notes.append("obs_hard_stop")

        # 2. Geofence horizontal soft clamp (prevent moving further outside radius; allow returning inward!)
        if self.home["valid"] and _finite(self._lpos["x"], self._lpos["y"]):
            rn = self._lpos["x"] - self.home["n"]
            re = self._lpos["y"] - self.home["e"]
            r_dist = math.hypot(rn, re)
            soft_r = max(0.5, self.cfg.geofence_radius_m - self.cfg.geofence_soft_margin_m)
            if r_dist >= soft_r and r_dist > 1e-4:
                out_u = np.array([rn / r_dist, re / r_dist], dtype=np.float64)
                v_out = float(v_xy.dot(out_u))
                if v_out > 0.0:
                    v_xy = v_xy - out_u * v_out
                    notes.append("geofence_xy_clamp")

        # 3. Altitude bounds (NED vd > 0 is DOWN, vd < 0 is UP)
        h = self.current_agl()
        if _finite(h):
            if h >= self.cfg.max_agl_m and vd < 0.0:
                vd = 0.0
                notes.append("geofence_max_agl_clamp")
            if (not allow_low_descent) and h <= self.cfg.min_agl_m and vd > 0.0:
                vd = 0.0
                notes.append("geofence_min_agl_clamp")

        # 4. VIO degraded speed cap
        max_xy = self.cfg.max_xy_vel_ms
        if self._vio_bad_since is not None:
            max_xy = min(max_xy, self.cfg.vio_degraded_speed_ms)

        # 5. Hard kinematic clamps
        sp_now = float(np.linalg.norm(v_xy))
        if sp_now > max_xy:
            v_xy = v_xy * (max_xy / sp_now)
        vd = max(-self.cfg.max_z_up_ms, min(self.cfg.max_z_dn_ms, float(vd)))
        yaw_rate = max(-self.cfg.max_yaw_rate_rads, min(self.cfg.max_yaw_rate_rads, float(yaw_rate)))
        return float(v_xy[0]), float(v_xy[1]), float(vd), float(yaw_rate), notes

    def _build_obs(self, t, dt, pilot_override=False):
        lp = self._lpos
        h = self.current_agl()
        bins = self._obs["bins"]
        bins_fresh = (bins is not None and _age_ok(t, self._obs["t"], self.cfg.max_obs_age_s))
        lpos_fresh = (_age_ok(t, lp["t"], self.cfg.max_lpos_age_s) and lp["xy_valid"] and lp["z_valid"])
        fresh = lpos_fresh and (bins_fresh or not self.cfg.require_obs) and _finite(h)
        perc_fresh = (self._rth_perc_t is None
                      or _age_ok(t, self._rth_perc_t, self.cfg.max_rth_perc_age_s))
        att_fresh = _age_ok(t, self._att["t"], self.cfg.max_vio_age_s)
        return {
            "t": float(t),
            "dt": float(dt),
            "pos_ned": (lp["x"], lp["y"], lp["z"]),
            "vel_ned": (lp["vx"], lp["vy"], lp["vz"]),
            "yaw": lp["heading"],
            "roll": self._att["roll"] if att_fresh else 0.0,
            "pitch": self._att["pitch"] if att_fresh else 0.0,
            "h": h,
            "h_valid": _finite(h),
            "dist_bottom_valid": bool(lp["dist_bottom_valid"]),
            "bins": bins if bins is not None else np.full(OBS_NB, OBS_UNKNOWN, dtype=np.uint16),
            "bins_fresh": bins_fresh,
            "home": dict(self.home),
            "mapped": self._mapped if perc_fresh else None,
            "fix": self._pad_fix if perc_fresh else None,
            "fresh": fresh,
            "pilot_override": bool(pilot_override),
            "overhead_clear": bool(self._overhead_clear) if perc_fresh else False,
            "battery_v_cell": self._bat.get("v_cell_ema") if self._bat.get("v_cell_ema") is not None else self._bat["v_cell"],
            "battery_rem": self._bat["remaining"] if math.isfinite(self._bat["remaining"]) else None,
            "esc_max_c": self._esc["max_c"] if (t - self._esc["t"]) <= self.cfg.max_esc_age_s else None,
            "vio_quality": self._vio["quality"],
            "vio_source": self._vio["source"],
            "breadcrumbs": self.breadcrumbs.as_list(),
        }

    # ------------------------------------------------------------------
    # Publishing helpers (strict dry_run gate + no-arm invariant)
    # ------------------------------------------------------------------

    def _emit_setpoint(self, t, mode_pos, mode_vel, pos_ned=None, vel_ned=None, yaw=None, yawspeed=None):
        self._last_cmd_out = {
            "t": float(t), "position": bool(mode_pos), "velocity": bool(mode_vel),
            "pos_ned": pos_ned, "vel_ned": vel_ned, "yaw": yaw, "yawspeed": yawspeed,
            "published": (not self.cfg.dry_run),
        }
        self._pub_hist.append(float(t))
        if self.cfg.dry_run:
            return
        self.transport.publish_offboard_control_mode(t, position=mode_pos, velocity=mode_vel)
        self.transport.publish_trajectory_setpoint(
            t, pos_ned=pos_ned, vel_ned=vel_ned, yaw=yaw, yawspeed=yawspeed)

    def _emit_command(self, t, command, param1=0.0, param2=0.0, param3=0.0):
        if int(command) == CMD_COMPONENT_ARM_DISARM:
            raise RuntimeError("SAFETY VIOLATION: OffboardExecutive cannot arm/disarm FC")
        if self.cfg.dry_run:
            return
        self.transport.publish_vehicle_command(t, int(command), param1, param2, param3)

    # ------------------------------------------------------------------
    # Main 20 Hz executive tick
    # ------------------------------------------------------------------

    def _rebase_on_clock_jump(self, t):
        """Rebase future-stamped timers and invalidate pre-jump stale sensors on backward clock jumps."""
        if self._last_step_t is not None and t < self._last_step_t - 0.5:
            for snap in (self._status, self._land, self._lpos, self._rc,
                         self._bat, self._esc, self._vio, self._att, self._obs):
                if _finite(snap.get("t")) and snap["t"] > t + 0.5:
                    snap["t"] = -1e9
            if self._prev_rc is not None and _finite(self._prev_rc.get("t")) and self._prev_rc["t"] > t + 0.5:
                self._prev_rc = None
            if self._rth_perc_t is not None and self._rth_perc_t > t + 0.5:
                self._rth_perc_t = None
            while self._pub_hist and self._pub_hist[-1] > t + 0.05:
                self._pub_hist.pop()
        for attr in ("_t_enter", "_mode_cmd_sent_t", "_mode_cmd_last_t",
                     "_t_land_start", "_t_land_cmd",
                     "_low_bat_since", "_crit_bat_since", "_esc_hot_since",
                     "_vio_bad_since", "_vio_ok_since", "_mission_start_t"):
            tv = getattr(self, attr, None)
            if tv is not None and tv > t + 0.05:
                setattr(self, attr, t)

    def step(self, t):
        """Run one executive tick at timestamp t (s). Returns current status summary dict."""
        t = _valid_t(t)
        if t is None:
            if self.state not in (STATE_IDLE, STATE_PREFLIGHT_FAIL, STATE_CANCELLED, STATE_FAULT):
                self.state = STATE_FAULT
                self.active_mode = "none"
                self.target_mode = "none"
                self._clear_active_timers()
                self.last_reason = "non-finite step timestamp -> stopping stream"
            return self.status()
        self._rebase_on_clock_jump(t)
        dt = (t - self._last_step_t) if self._last_step_t is not None else (1.0 / self.cfg.rate_hz)
        dt = max(0.0, min(dt, 0.5))
        self._last_step_t = t

        # Nothing to stream in passive states
        if self.state in (STATE_IDLE, STATE_PREFLIGHT_FAIL, STATE_CANCELLED, STATE_FAULT):
            return self.status(t)

        # 1. Check FC heartbeat / status loss first
        if not _age_ok(t, self._status["t"], self.cfg.fc_loss_timeout_s):
            self.state = STATE_FAULT
            self.active_mode = "none"
            self.target_mode = "none"
            self._clear_active_timers()
            self.last_reason = "FC heartbeat lost (age=%.2f s)" % (t - self._status["t"])
            self._log_event(t, "FAULT: %s -> stopping Offboard stream" % self.last_reason)
            return self.status(t)

        # 2. Landing completion & pilot-override monitor
        if self.state == STATE_LANDING:
            if self._status["arming_state"] != ARMING_STATE_ARMED or self._land["landed"]:
                self.state = STATE_IDLE
                self.active_mode = "none"
                self.target_mode = "none"
                self.last_reason = "landed"
                self._clear_active_timers()
                self._log_event(t, "landing complete -> IDLE")
                return self.status(t)
            # Pilot takeover ALWAYS overrides landing (never stream or re-send AUTO_LAND against pilot!)
            ov_reason = self._check_pilot_override(t)
            if ov_reason is not None:
                self.cancel(t, reason=ov_reason, pilot=True)
                return self.status(t)
            if self._status["nav_state"] == NAV_AUTO_LAND:
                # Auto.Land accepted and active: stop streaming Offboard setpoints
                self._land_accepted = True
                return self.status(t)
            if self._land_cmd_rejected is not None:
                rej = self._land_cmd_rejected
                if self._status["nav_state"] == NAV_OFFBOARD:
                    self._emit_command(t, CMD_DO_SET_MODE, *PX4_MODE_POSCTL)
                self.state = STATE_FAULT
                self.active_mode = "none"
                self.target_mode = "none"
                self.last_reason = "AUTO_LAND command rejected (ack=%d)" % rej
                self._clear_active_timers()
                self._log_event(t, "FAULT: %s -> handed off to POSCTL" % self.last_reason)
                return self.status(t)
            # Re-send Auto.Land command briefly while keeping gentle hold until FC switches to AUTO_LAND
            land_start = self._t_land_start if self._t_land_start is not None else t
            if (t - land_start) <= self.cfg.land_mode_timeout_s:
                self._emit_setpoint(t, False, True, vel_ned=(0.0, 0.0, 0.0), yawspeed=0.0)
                if (t - (self._t_land_cmd if self._t_land_cmd is not None else 0.0)) >= 0.4:
                    self._emit_command(t, CMD_DO_SET_MODE, *PX4_MODE_LAND)
                    self._t_land_cmd = t
                return self.status(t)
            # Timed out waiting for AUTO_LAND -> hand FC cleanly back to POSCTL and stop stream
            if self._status["nav_state"] == NAV_OFFBOARD:
                self._emit_command(t, CMD_DO_SET_MODE, *PX4_MODE_POSCTL)
            self.state = STATE_FAULT
            self.active_mode = "none"
            self.target_mode = "none"
            self.last_reason = "AUTO_LAND mode request timed out"
            self._clear_active_timers()
            self._log_event(t, "FAULT: %s -> handed off to POSCTL" % self.last_reason)
            return self.status(t)

        # 3. Highest-priority pilot takeover & FC failsafe check (EVERY active tick)
        ov_reason = self._check_pilot_override(t)
        if ov_reason is not None:
            self.cancel(t, reason=ov_reason, pilot=True)
            return self.status(t)
        if self._status["failsafe"]:
            self.cancel(t, reason="FC failsafe active", pilot=False)
            return self.status(t)

        # 4. Local position freshness / validity check (including v_xy_valid & finite heading!)
        lp = self._lpos
        lpos_age = t - lp["t"]
        if (not _age_ok(t, lp["t"], 1.0)
                or not (lp["xy_valid"] and lp["z_valid"] and lp["v_xy_valid"]
                        and lp.get("heading_valid", True)
                        and _finite(lp["x"], lp["y"], lp["z"], lp["vx"], lp["vy"], lp["vz"], lp["heading"]))):
            self.state = STATE_FAULT
            self.active_mode = "none"
            self.target_mode = "none"
            self._clear_active_timers()
            self.last_reason = "local position invalid/stale (age=%.2f s) -> stopping stream" % lpos_age
            self._log_event(t, "FAULT: %s" % self.last_reason)
            return self.status(t)

        # 5. ENTERING state: 20 Hz 2.0 s current-pose pre-stream -> DO_SET_MODE (1, 6) -> verify ACK + OFFBOARD
        if self.state == STATE_ENTERING:
            n0, e0, d0, yaw0 = self._enter_pose
            self._emit_setpoint(t, True, False, pos_ned=(n0, e0, d0), vel_ned=(0.0, 0.0, 0.0),
                                yaw=yaw0, yawspeed=0.0)
            elapsed = t - self._t_enter
            if self.cfg.dry_run:
                # In dry-run / shadow mode, never send DO_SET_MODE; transition after prestream for logging only
                if elapsed >= self.cfg.prestream_s:
                    self.state = STATE_ACTIVE_RTH if self.target_mode == "rth" else STATE_ACTIVE_MISSION
                    self.active_mode = self.target_mode
                    if self.state == STATE_ACTIVE_MISSION:
                        self._mission_start_t = t
                    self._log_event(t, "DRY-RUN shadow %s active (no FC commands published)" % self.active_mode)
                return self.status(t)

            if self._mode_cmd_sent_t is None:
                if elapsed >= self.cfg.prestream_s:
                    self._emit_command(t, CMD_DO_SET_MODE, *PX4_MODE_OFFBOARD)
                    self._mode_cmd_sent_t = t
                    self._mode_cmd_last_t = t
                    self._log_event(t, "sent DO_SET_MODE(1, 6) Offboard after %.2f s pre-stream" % elapsed)
                return self.status(t)

            if self._mode_cmd_rejected is not None:
                if self._status["nav_state"] == NAV_OFFBOARD:
                    self._emit_command(t, CMD_DO_SET_MODE, *PX4_MODE_POSCTL)
                self.cancel(t, reason="Offboard entry rejected (ack=%d)" % self._mode_cmd_rejected, pilot=False)
                self.state = STATE_PREFLIGHT_FAIL
                return self.status(t)

            ack_ok = (self._mode_cmd_acked or not self.cfg.require_cmd_ack)
            nav_ok = (self._status["nav_state"] == NAV_OFFBOARD)
            if ack_ok and nav_ok:
                self.state = STATE_ACTIVE_RTH if self.target_mode == "rth" else STATE_ACTIVE_MISSION
                self.active_mode = self.target_mode
                if self.state == STATE_ACTIVE_MISSION:
                    self._mission_start_t = t
                self._log_event(t, "Offboard confirmed -> %s" % self.state)
                return self.status(t)

            if (t - self._mode_cmd_sent_t) >= self.cfg.mode_ack_timeout_s:
                if nav_ok:
                    # FC already switched to OFFBOARD (e.g. ACK dropped over BEST_EFFORT DDS):
                    # cleanly command POSCTL before stopping stream so COM_OF_LOSS_T failsafe isn't tripped!
                    self._emit_command(t, CMD_DO_SET_MODE, *PX4_MODE_POSCTL)
                self.cancel(t, reason="Offboard entry timed out (ack=%s, nav=%s)" % (
                    self._mode_cmd_acked, NAV_NAMES.get(self._status["nav_state"], str(self._status["nav_state"]))),
                    pilot=False)
                self.state = STATE_PREFLIGHT_FAIL
                return self.status(t)

            if (not self._mode_cmd_acked and not nav_ok
                    and self._mode_cmd_last_t is not None and (t - self._mode_cmd_last_t) >= 0.4):
                self._emit_command(t, CMD_DO_SET_MODE, *PX4_MODE_OFFBOARD)
                self._mode_cmd_last_t = t
            return self.status(t)

        # 6. Runtime health monitors (EKF reset, battery reserve, VIO degradation, hard geofence)
        if self._ekf_reset_detected and self.cfg.ekf_reset_abort and self.state != STATE_HOLDING:
            self._enter_hold(t, "EKF reset step %.2f m (> %.2f m)" % (
                self._ekf_reset_step_m, self.cfg.max_ekf_reset_step_m))

        self._check_battery_health(t)
        if self.state == STATE_LANDING:
            return self.status(t)
        self._check_esc_health(t)
        self._check_mission_budget(t)
        self._check_vio_health(t)
        self._check_geofence_hard(t)
        if self.state == STATE_LANDING:
            return self.status(t)

        # 7. HOLDING state: command zero velocity / hold pose and keep Offboard alive for pilot or resume
        if self.state == STATE_HOLDING:
            self._emit_setpoint(t, False, True, vel_ned=(0.0, 0.0, 0.0), yawspeed=0.0)
            return self.status(t)

        # 8. Dispatch active controller (Mission or RTH)
        obs = self._build_obs(t, dt, pilot_override=False)
        if self.state == STATE_ACTIVE_MISSION:
            action = self.mission_ctrl.step_exec(obs)
            self._last_mission_action = action
            for ev in action.get("events") or ():
                self._log_event(t, "[mission] %s" % ev)
            if action.get("request_rth"):
                m_meta = action.get("meta") or {}
                rth_h = m_meta.get("rth_height_m", self._last_rth_height)
                if rth_h is None or not _finite(rth_h):
                    rth_h = self._last_rth_height
                else:
                    rth_h = max(self.cfg.min_agl_m, min(self.cfg.max_agl_m, float(rth_h)))
                rth_bc = bool(m_meta.get("rth_use_breadcrumbs", self._last_rth_use_bc))
                self.start_rth(t, height_m=rth_h, use_breadcrumbs=rth_bc,
                               reason=action.get("reason") or "mission_rth_handoff")
                if self.state == STATE_ACTIVE_RTH:
                    action = self.rth_ctrl.step_exec(obs)
                    self._last_rth_action = action
                    for ev in action.get("events") or ():
                        self._log_event(t, "[rth] %s" % ev)
                    self._execute_action(t, action, is_rth=True)
                return self.status(t)
            if action.get("done") and not action.get("request_land"):
                self._enter_hold(t, action.get("reason") or "mission complete (holding)")
                self._emit_setpoint(t, False, True, vel_ned=(0.0, 0.0, 0.0), yawspeed=0.0)
                return self.status(t)
            self._execute_action(t, action, is_rth=False)
            return self.status(t)

        if self.state == STATE_ACTIVE_RTH:
            action = self.rth_ctrl.step_exec(obs)
            self._last_rth_action = action
            for ev in action.get("events") or ():
                self._log_event(t, "[rth] %s" % ev)
            self._execute_action(t, action, is_rth=True)
            return self.status(t)

        return self.status(t)

    def _check_battery_health(self, t):
        if not self.cfg.require_battery:
            return
        bt = self._bat
        if not _age_ok(t, bt["t"], self.cfg.max_bat_age_s) or not bt["connected"]:
            return
        vc = bt["v_cell_ema"] if bt.get("v_cell_ema") is not None else bt["v_cell"]
        rem = bt["remaining"]
        rem_low = (self.cfg.use_battery_rem_gate and math.isfinite(rem) and rem <= self.cfg.low_bat_rth_rem)
        is_low = ((vc is not None and vc <= self.cfg.low_bat_rth_v_cell)
                  or rem_low
                  or bt["warning"] >= 1)
        is_crit = ((vc is not None and vc <= self.cfg.crit_bat_land_v_cell) or bt["warning"] >= 2)

        if is_low:
            if self._low_bat_since is None:
                self._low_bat_since = t
            elif ((t - self._low_bat_since) >= self.cfg.bat_debounce_s
                  and (self.state == STATE_ACTIVE_MISSION
                       or (self.state == STATE_HOLDING
                           and (self.active_mode == "mission"
                                or (self._rth_paused_by_vio and self._supervisor_ok(t)))))):
                self._log_event(t, "low battery (v_cell_ema=%s, rem=%s) -> automatic RTH" % (
                    ("%.2fV" % vc) if vc is not None else "?",
                    ("%.0f%%" % (rem * 100)) if math.isfinite(rem) else "?"))
                self.start_rth(t, height_m=self._last_rth_height, use_breadcrumbs=True,
                               reason="low_battery_auto_rth")
        else:
            self._low_bat_since = None

        if is_crit:
            if self._crit_bat_since is None:
                self._crit_bat_since = t
            elif (t - self._crit_bat_since) >= self.cfg.bat_debounce_s and self.state in (
                STATE_ACTIVE_MISSION, STATE_ACTIVE_RTH, STATE_HOLDING
            ):
                self._log_event(t, "critical battery (v_cell_ema=%s) -> commanding Auto.Land" % (
                    ("%.2fV" % vc) if vc is not None else "?"))
                self._initiate_landing(t, "critical_battery_land")
        else:
            self._crit_bat_since = None

    def _check_esc_health(self, t):
        if not self.cfg.esc_thermal_gate_enabled:
            self._esc_hot_since = None
            return
        esc = self._esc
        if esc["max_c"] is None or esc.get("edt_suspect") or not _age_ok(t, esc["t"], self.cfg.max_esc_age_s):
            self._esc_hot_since = None
            return
        max_c = esc["max_c"]
        if max_c >= self.cfg.esc_warn_c and not self._esc_warned:
            self._esc_warned = True
            self._log_event(t, "ESC high temp warning: %.1f C (>= %.1f C)" % (max_c, self.cfg.esc_warn_c))
        elif max_c < (self.cfg.esc_warn_c - 5.0):
            self._esc_warned = False

        if max_c >= self.cfg.esc_rth_max_c:
            if self._esc_hot_since is None:
                self._esc_hot_since = t
            elif (t - self._esc_hot_since) >= self.cfg.esc_debounce_s and self.state == STATE_ACTIVE_MISSION:
                self._log_event(t, "ESC overtemp %.1f C (>= %.1f C for %.1f s) -> automatic RTH" % (
                    max_c, self.cfg.esc_rth_max_c, self.cfg.esc_debounce_s))
                self.start_rth(t, height_m=self._last_rth_height, use_breadcrumbs=True,
                               reason="esc_overtemp_auto_rth")
        else:
            self._esc_hot_since = None

    def _check_mission_budget(self, t):
        if (self.state == STATE_ACTIVE_MISSION and self._mission_start_t is not None
                and self.cfg.max_mission_duration_s > 0.0):
            elapsed = t - self._mission_start_t
            if elapsed >= self.cfg.max_mission_duration_s:
                self._log_event(t, "mission time budget %.0f s reached -> automatic RTH" % elapsed)
                self.start_rth(t, height_m=self._last_rth_height, use_breadcrumbs=True,
                               reason="mission_budget_auto_rth")

    def _check_vio_health(self, t):
        if not self.cfg.require_vio:
            self._vio_bad_since = None
            self._vio_ok_since = None
            return
        vo = self._vio
        # Per Dec 14-15 logs (#12): fresh source='lidar' is healthy even when OpenVINS q<50;
        # degrade when supervisor drops to none / stale / high lag / ekf_vel_suspect or vio q < min_vio_quality.
        bad = not self._supervisor_ok(t)
        if bad:
            self._vio_ok_since = None
            src = str(vo.get("source") or "none").lower()
            if self._vio_bad_since is None:
                self._vio_bad_since = t
                self._log_event(t, "VIO/supervisor degraded (q=%d, src=%s, lag=%.0f ms, ekf_pois=%s): capping speed to %.2f m/s" % (
                    vo["quality"], vo["source"], vo["lag_ms"], bool(vo.get("ekf_vel_suspect")),
                    self.cfg.vio_degraded_speed_ms))
            elif (t - self._vio_bad_since) >= self.cfg.vio_drop_timeout_s:
                if self.state == STATE_ACTIVE_MISSION:
                    reason = "VIO/supervisor degraded > %.1f s (q=%d, src=%s, ekf_pois=%s)" % (
                        self.cfg.vio_drop_timeout_s, vo["quality"], vo["source"], bool(vo.get("ekf_vel_suspect")))
                    if self.cfg.vio_loss_action == "rth":
                        self._log_event(t, "%s -> auto RTH" % reason)
                        self.start_rth(t, height_m=self._last_rth_height, use_breadcrumbs=True, reason="vio_loss_rth")
                    else:
                        self._enter_hold(t, reason)
                elif self.state == STATE_ACTIVE_RTH:
                    # Total supervisor loss (none/stale) or EKF velocity poisoning during RTH must hold
                    # rather than flying/landing blindly on dead-reckoned or poisoned EKF; mark paused
                    # so healthy recovery resumes RTH automatically instead of deadlocking forever.
                    if (src in ("none", "holdover", "land")
                            or not _age_ok(t, vo["t"], self.cfg.max_vio_age_s)
                            or vo.get("ekf_vel_suspect")):
                        reason = "VIO/supervisor lost during RTH > %.1f s (src=%s, ekf_pois=%s)" % (
                            self.cfg.vio_drop_timeout_s, vo["source"], bool(vo.get("ekf_vel_suspect")))
                        self._enter_hold(t, reason)
                        self._rth_paused_by_vio = True
        else:
            self._vio_bad_since = None
            if (self.state == STATE_HOLDING and self._rth_paused_by_vio
                    and not self._pilot_override_flag and not self._ekf_reset_detected):
                if self._vio_ok_since is None or t < self._vio_ok_since:
                    self._vio_ok_since = t
                elif (t - self._vio_ok_since) >= 1.5:
                    self._rth_paused_by_vio = False
                    self._vio_ok_since = None
                    raw_rth = getattr(self.rth_ctrl, "rth", self.rth_ctrl)
                    if self.rth_ctrl is not None and getattr(raw_rth, "phase", None) not in ("hold", "cancel", "land"):
                        self.state = STATE_ACTIVE_RTH
                        self.active_mode = "rth"
                        self.last_reason = "vio_recovered_resume_rth"
                        self._log_event(t, "VIO/supervisor recovered -> resuming ACTIVE_RTH")
                    else:
                        self.start_rth(t, height_m=self._last_rth_height, use_breadcrumbs=self._last_rth_use_bc,
                                       reason="vio_recovered_rth")

    def _check_geofence_hard(self, t):
        if self.state != STATE_ACTIVE_MISSION:
            return
        hd = self.home_dist_m()
        h = self.current_agl()
        xy_breach = (hd is not None and hd > self.cfg.geofence_radius_m + self.cfg.geofence_hard_margin_m)
        z_breach = (_finite(h) and h > self.cfg.max_agl_m + 0.35)
        if xy_breach or z_breach:
            reason = "geofence breach (dist=%.2f m / max %.1f m, agl=%.2f m / max %.1f m)" % (
                hd or 0.0, self.cfg.geofence_radius_m, h if _finite(h) else 0.0, self.cfg.max_agl_m)
            if self.cfg.geofence_action == "rth":
                self._log_event(t, "%s -> auto RTH" % reason)
                self.start_rth(t, height_m=self._last_rth_height, use_breadcrumbs=True, reason="geofence_rth")
            else:
                self._enter_hold(t, reason)

    def _initiate_landing(self, t, reason):
        self.state = STATE_LANDING
        self.last_reason = str(reason)
        self._t_land_start = t
        self._t_land_cmd = t
        self._land_accepted = False
        self._land_cmd_rejected = None
        self._emit_command(t, CMD_DO_SET_MODE, *PX4_MODE_LAND)
        self._emit_setpoint(t, False, True, vel_ned=(0.0, 0.0, 0.0), yawspeed=0.0)
        self._log_event(t, "commanded Auto.Land (1, 4, 6): %s" % reason)

    def _pos_setpoint_safe(self, t, pn, pe, pd, allow_low_descent=False):
        """Verify pos_vel_ned position target lies inside geofence, AGL bounds, and obstacle shield."""
        if not _finite(pn, pe, pd):
            return False
        if self.home["valid"]:
            if math.hypot(pn - self.home["n"], pe - self.home["e"]) > self.cfg.geofence_radius_m:
                return False
            agl_sp = -(pd - self.home["d"]) + self.home["h_ground"]
            if agl_sp > self.cfg.max_agl_m + 0.05:
                return False
            if (not allow_low_descent) and agl_sp < self.cfg.min_agl_m - 0.05:
                return False
        lp = self._lpos
        if _finite(lp["x"], lp["y"]):
            dn, de = pn - lp["x"], pe - lp["y"]
            step_d = math.hypot(dn, de)
            if step_d > 2.0:
                return False
            if step_d > 0.05:
                # Reuse velocity shield along position-pull direction to catch obstacle/unknown pull
                _sv_n, _sv_e, _sv_d, _s_yr, p_notes = self._apply_safety_shield(
                    t, dn / step_d * 0.5, de / step_d * 0.5, 0.0, 0.0, allow_low_descent=allow_low_descent)
                if p_notes:
                    return False
        return True

    def _execute_action(self, t, action, is_rth=False):
        mode = action.get("mode", "hold")
        if mode == "cancel":
            self.cancel(t, reason=action.get("reason") or "controller_cancel", pilot=False)
            return
        if action.get("request_land") or mode == "land":
            self._initiate_landing(t, action.get("reason") or ("rth_land" if is_rth else "mission_land"))
            return
        if action.get("request_hold") or mode == "hold":
            self._enter_hold(t, action.get("reason") or "controller_hold")
            self._emit_setpoint(t, False, True, vel_ned=(0.0, 0.0, 0.0), yawspeed=0.0)
            return

        allow_low_descent = bool(is_rth and action.get("phase") in ("descend", "land"))
        vn = float(action.get("vn", 0.0)) if _finite(action.get("vn")) else 0.0
        ve = float(action.get("ve", 0.0)) if _finite(action.get("ve")) else 0.0
        vd = float(action.get("vd", 0.0)) if _finite(action.get("vd")) else 0.0
        yr = float(action.get("yaw_rate", 0.0)) if _finite(action.get("yaw_rate")) else 0.0

        s_vn, s_ve, s_vd, s_yr, shield_notes = self._apply_safety_shield(
            t, vn, ve, vd, yr, allow_low_descent=allow_low_descent)
        if shield_notes:
            # If the safety shield clamped/stopped velocity, downgrade pos_vel_ned -> vel_ned
            # so a distant position setpoint cannot override the obstacle/geofence stop!
            mode = "vel_ned"

        if mode == "pos_vel_ned" and _finite(action.get("pn"), action.get("pe"), action.get("pd")):
            pn, pe, pd = float(action["pn"]), float(action["pe"]), float(action["pd"])
            if not self._pos_setpoint_safe(t, pn, pe, pd, allow_low_descent=allow_low_descent):
                mode = "vel_ned"

        if mode == "pos_vel_ned" and _finite(action.get("pn"), action.get("pe"), action.get("pd")):
            pn, pe, pd = float(action["pn"]), float(action["pe"]), float(action["pd"])
            yaw_sp = action.get("yaw")
            if yaw_sp is not None and _finite(yaw_sp):
                self._emit_setpoint(t, True, True, pos_ned=(pn, pe, pd), vel_ned=(s_vn, s_ve, s_vd),
                                    yaw=float(wrap_pi(yaw_sp)), yawspeed=s_yr)
            else:
                self._emit_setpoint(t, True, True, pos_ned=(pn, pe, pd), vel_ned=(s_vn, s_ve, s_vd),
                                    yaw=None, yawspeed=s_yr)
        else:
            self._emit_setpoint(t, False, True, pos_ned=None, vel_ned=(s_vn, s_ve, s_vd),
                                yaw=None, yawspeed=s_yr)

    # ------------------------------------------------------------------
    # Shared status snapshot (/dev/shm/drone_vio/.offboard.json contract)
    # ------------------------------------------------------------------

    def status(self, t=None):
        """Return JSON-serializable status dict matching /dev/shm/drone_vio/.offboard.json contract."""
        now_t = _valid_t(t)
        if now_t is None:
            now_t = _valid_t(self._last_step_t)
        if now_t is None:
            now_t = float(time.time())
        while self._pub_hist and ((now_t - self._pub_hist[0]) > 2.0 or self._pub_hist[0] > now_t + 0.05):
            self._pub_hist.popleft()
        off_hz = round(len(self._pub_hist) / 2.0, 1) if len(self._pub_hist) >= 2 else 0.0

        ready = self.check_entry_ready(now_t, allow_active_offboard_handoff=(self.state == STATE_ACTIVE_MISSION))
        hd = self.home_dist_m()
        min_obs = self.min_obstacle_m(now_t)
        esc_fresh = _age_ok(now_t, self._esc["t"], self.cfg.max_esc_age_s)

        # Mission block
        m_act = self._last_mission_action or {}
        m_meta = m_act.get("meta") or {}
        wp_d = m_meta.get("wp_dist_m")
        if wp_d is not None and not _finite(wp_d):
            wp_d = None
        mission_info = {
            "id": str(m_meta.get("mission_id", "")),
            "name": str(m_meta.get("mission_name", "")),
            "phase": str(m_act.get("phase", "idle")),
            "task_idx": int(m_meta.get("task_idx", 0)),
            "task_count": int(m_meta.get("task_count", 0)),
            "task_type": str(m_meta.get("task_type", "")),
            "wp_dist_m": wp_d,
            "detour_active": bool(m_meta.get("detour_active", False)),
            "progress_pct": int(m_meta.get("progress_pct", 0)),
            "reason": str(m_act.get("reason", "")),
            "waypoints_ned": m_meta.get("waypoints_ned", []),
            "events": list(m_act.get("events") or []),
        }

        # RTH block
        r_act = self._last_rth_action or {}
        r_meta = r_act.get("meta") or {}
        pf = self._pad_fix or {}
        rth_info = {
            "phase": str(r_act.get("phase", "idle")),
            "reason": str(r_act.get("reason", "")),
            "fallback": bool(r_act.get("fallback", False)),
            "landing_tier": r_meta.get("landing_tier"),
            "home_dist_m": round(hd, 3) if (hd is not None and _finite(hd)) else None,
            "pad_locked": bool(pf.get("locked", False)),
            "pad_ids": list(pf.get("ids") or []),
            "detour_active": bool(r_meta.get("detour_active", False)),
            "events": list(r_meta.get("events") or r_act.get("events") or []),
        }

        return {
            "t": time.time(),
            "sim_t": round(now_t, 3),
            "dry_run": bool(self.cfg.dry_run),
            "state": self.state,
            "active_mode": self.active_mode,
            "last_reason": self.last_reason,
            "cmd_seq": int(self.cmd_seq),
            "breadcrumbs_n": len(self.breadcrumbs.points),
            "ready": ready,
            "home": dict(self.home),
            "safety": {
                "pilot_override": bool(self._pilot_override_flag),
                "ekf_reset_detected": bool(self._ekf_reset_detected),
                "ekf_vel_suspect": bool(self._vio.get("ekf_vel_suspect", False)),
                "geofence_dist_m": round(hd, 3) if (hd is not None and _finite(hd)) else None,
                "geofence_radius_m": round(self.cfg.geofence_radius_m, 2),
                "min_obs_m": round(min_obs, 3) if (min_obs is not None and _finite(min_obs)) else None,
                "battery_v_cell": round(self._bat["v_cell"], 3) if (self._bat["v_cell"] is not None and _finite(self._bat["v_cell"])) else None,
                "battery_v_cell_ema": round(self._bat["v_cell_ema"], 3) if (self._bat.get("v_cell_ema") is not None and _finite(self._bat["v_cell_ema"])) else None,
                "esc_max_c": round(self._esc["max_c"], 1) if (self._esc["max_c"] is not None and _finite(self._esc["max_c"]) and esc_fresh) else None,
                "esc_temps_c": [round(c, 1) for c in self._esc["temps_c"] if _finite(c)] if esc_fresh else [],
                "esc_edt_suspect": bool(self._esc.get("edt_suspect", False)) if esc_fresh else False,
                "vio_q": int(self._vio["quality"]),
                "vio_source": str(self._vio["source"]),
                "offboard_hz": off_hz,
            },
            "mission": mission_info,
            "rth": rth_info,
            "events": list(self.events)[-12:],
        }


def write_status_atomic(path, status_dict):
    """Write status JSON atomically (tmpfs /dev/shm/drone_vio/.offboard.json); never raises on I/O glitch."""
    try:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(status_dict, f, allow_nan=False)
        os.replace(tmp, path)
        return True
    except (OSError, ValueError):
        return False
