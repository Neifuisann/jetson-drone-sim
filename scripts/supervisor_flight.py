#!/usr/bin/env python3
"""Offboard & POSCTL flight profiles for testing pos_supervisor.py vs vio_px4.py vs EV-off in PX4 SITL.

Profiles (--profile):
  faults               (~110 s airborne) hover -> settle -> two Gazebo EntityWrench sideways pushes
                       (32 s East, 41 s North, 2.5 m/s^2 for 0.8 s) -> 360-deg yaw rotation
                       (50-62 s at 30 deg/s) -> hover through corridor/jumps/restart (62-108 s) -> land.
  hover3m              (180 s airborne) steady 3.0-minute hover at 1.5 m -> land, for hover error
                       p50/p95 and 3-minute drift measurement.
  cruise_alias         (Mode 1, default 60 s) smooth +-0.8 m/s East/West cruises across the
                       indoor_white_floor glossy white patch (ENU x in [1.8, 8.8], y in [-3.2, 3.2]);
                       flies out to dE=7.5 m then cruises backward at body-FRD vx=-0.80 m/s over the
                       white patch (t_air ~20-26.5 s and ~47-53.5 s) -> land.
  posctl_hover         (Mode 2, default 70 s) climbs to alt in OFFBOARD, switches PX4 to Position mode
                       (POSCTL, nav_state=2), and streams centred ManualControlSetpoint (roll=pitch=
                       yaw=throttle=0, SOURCE_MAVLINK_0) on /fmu/in/manual_control_input at 20 Hz
                       (>= 10 Hz) so pos_supervisor.py genuinely enters hover_calm / hover == 1 -> land.
  multizone_excursion  (Mode 4, default 120 s) smooth 18.0 m (> 10 m) multi-zone excursion along the
                       indoor_multizone clear lane (NED dE=0 -> 4 -> 8 -> 12 -> 16 -> 18 m -> 0) at
                       0.35 m/s outbound (matches AutoMap extend_period_s=8 s / rmax=8 m for 0 misses)
                       with 2.5 s pauses, returning at 0.55 m/s -> land.
  stop_go_accel        (Mode 6, default 65 s) alternating 2.0-2.2 m/s^2 (1.5-2.5 m/s^2) jerk-limited
                       stop-and-go bursts along E/W ([-2.8, +2.8] m) and N/S ([-2.2, +2.2] m) with
                       pos+vel+acc feedforward so ~250 ms EV_vel lag is strongly excited -> land.
  corridor_yaw_spin    (Flight #7 log27, default 95 s) flies down indoor_corridor_alias from Section A
                       rank=3 (0,0) into Section B pure rank=2 core (0,16 m; verified rank=2 band
                       [12, 24] m, pure core [15, 22] m), performs a stationary +353 deg yaw spin over
                       19 s (18.6 deg/s = 0.324 rad/s, triggering belly yaw-blink), then cruises 16 ->
                       22 -> 13 m inside rank=2 (corridor-slide test) before returning to rank=3 at 5 m.
  alt_mode_override    (Flight #7 log27, default 50 s) climbs to alt, enters POSCTL (nav_state=2) with
                       20 Hz centred sticks, commands mid-flight ALTCTL (nav_state=1, SA down) for
                       5.6 s (default 18.0-23.6 s), then returns cleanly to POSCTL (nav_state=2) -> land.

Usage:
  source scripts/env.sh
  python3 scripts/supervisor_flight.py --profile faults --alt 1.5 --sim-time
  python3 scripts/supervisor_flight.py --profile hover3m --alt 1.5 --sim-time
  python3 scripts/supervisor_flight.py --profile cruise_alias --world indoor_white_floor --alt 1.5 --sim-time
  python3 scripts/supervisor_flight.py --profile posctl_hover --world indoor --alt 1.5 --sim-time
  python3 scripts/supervisor_flight.py --profile multizone_excursion --world indoor_multizone --alt 1.5 --sim-time
  python3 scripts/supervisor_flight.py --profile stop_go_accel --world indoor --alt 1.5 --sim-time
  python3 scripts/supervisor_flight.py --profile corridor_yaw_spin --world indoor_corridor_alias --alt 1.5 --sim-time
  python3 scripts/supervisor_flight.py --profile alt_mode_override --world indoor --alt 1.5 --sim-time
"""
import argparse
import math
import os
import sys

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from px4_msgs.msg import (
        ManualControlSetpoint,
        OffboardControlMode,
        TrajectorySetpoint,
        VehicleCommand,
        VehicleLocalPosition,
        VehicleStatus,
    )
    _HAS_ROS = True
except ImportError:
    _HAS_ROS = False
    Node = object

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from kakute_push_test import Pusher, model_mass  # noqa: E402
except ImportError:
    Pusher = None

    def model_mass(_model):
        return 2.8

RATE_HZ = 20.0
PROFILES = (
    "faults",
    "hover3m",
    "cruise_alias",
    "posctl_hover",
    "multizone_excursion",
    "stop_go_accel",
    "corridor_yaw_spin",
    "alt_mode_override",
)
DEFAULT_DURATIONS = {
    "faults": 110.0,
    "hover3m": 180.0,
    "cruise_alias": 60.0,
    "posctl_hover": 70.0,
    "multizone_excursion": 120.0,
    "stop_go_accel": 65.0,
    "corridor_yaw_spin": 95.0,
    "alt_mode_override": 50.0,
}

# PX4 custom main mode numbers (px4_custom_mode.h) & VehicleStatus nav_state
PX4_MAIN_MODE_ALTCTL = 2
PX4_MAIN_MODE_POSCTL = 3
PX4_MAIN_MODE_OFFBOARD = 6
NAV_STATE_ALTCTL = 1
NAV_STATE_POSCTL = 2
NAV_STATE_OFFBOARD = 14


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _smooth_cos(u):
    return 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, u))))


def parse_wind(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        win, acc, deg = part.split(":")
        a, b = win.split("-", 1)
        out.append((float(a), float(b), float(acc), float(deg)))
    return out


def parse_gusts(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        a, b = toks[0].split("-", 1)
        lo, hi = toks[1].split("-", 1)
        step_s = float(toks[2]) if len(toks) > 2 and toks[2] else 1.5
        deg = float(toks[3]) if len(toks) > 3 and toks[3] else None
        out.append((float(a), float(b), float(lo), float(hi), max(0.2, step_s), deg))
    return out


def parse_pushes(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        t_s, dur_s, acc, deg = part.split(":")
        out.append((float(t_s), float(t_s) + float(dur_s), float(acc), float(deg)))
    return out


def parse_yaw_turns(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        win, deg = part.split(":", 1)
        a, b = win.split("-", 1)
        out.append((float(a), float(b), math.radians(float(deg))))
    return out


def parse_waypoints(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        t_s, xy = part.split(":", 1)
        dn, de = xy.split(",", 1)
        out.append((float(t_s), float(dn), float(de)))
    return sorted(out, key=lambda x: x[0])


def parse_window_pair(spec, default=(18.0, 23.6)):
    """Parse an "A-B" time window (s) into (a, b) with b > a."""
    if not spec:
        return float(default[0]), float(default[1])
    a_s, b_s = str(spec).strip().split("-", 1)
    a, b = float(a_s), float(b_s)
    if b <= a:
        raise ValueError("window end must exceed start: %r" % (spec,))
    return a, b


def eval_yaw_turns(elapsed, yaw0, yaw_turn_specs):
    """Evaluate wrapped target yaw (rad) at airborne elapsed time s."""
    dyaw = 0.0
    t = float(elapsed)
    for a_w, b_w, ang in yaw_turn_specs:
        if t >= a_w:
            frac = min(1.0, max(0.0, (t - a_w) / max(b_w - a_w, 1e-3)))
            dyaw += ang * frac
    return wrap(float(yaw0) + dyaw)


def default_yaw_turns(profile, traj=None):
    """Default yaw-turn schedule [(t0, t1, delta_rad), ...] for a flight profile."""
    if profile == "faults":
        return [(50.0, 62.0, math.radians(360.0))]
    if profile == "corridor_yaw_spin":
        if traj is not None and "spin_window" in getattr(traj, "meta", {}):
            t0, t1 = traj.meta["spin_window"]
            deg = float(traj.meta.get("spin_deg", 353.0))
            return [(float(t0), float(t1), math.radians(deg))]
        return [(28.0, 47.0, math.radians(353.0))]
    return []


# ---- Pure-Python analytical jerk-limited S-curve trajectory & POSCTL stick helpers ----------------

class SCurveLeg(object):
    """Exact C2-smooth jerk-limited 1D S-curve / trapezoidal leg between two NED points (dN, dE).

    Guarantees ds/dt == v, dv/dt == a analytically with zero numerical drift, exact peak
    acceleration <= a_max, and exact peak speed <= v_max.
    """

    def __init__(self, t0, p0, p1, v_max, a_max, t_jerk=0.15):
        self.t0 = float(t0)
        self.p0 = (float(p0[0]), float(p0[1]))
        self.p1 = (float(p1[0]), float(p1[1]))
        dn = self.p1[0] - self.p0[0]
        de = self.p1[1] - self.p0[1]
        self.dist = math.hypot(dn, de)
        self.dir = (dn / self.dist, de / self.dist) if self.dist > 1e-9 else (0.0, 0.0)
        v_max = max(0.05, float(v_max))
        a_max = max(0.1, float(a_max))
        t_j = max(0.0, float(t_jerk))

        if self.dist <= 1e-9:
            self.t_j = 0.0
            self.t_flat = 0.0
            self.t_acc = 0.0
            self.t_coast = 0.0
            self.a_eff = 0.0
            self.v_peak = 0.0
            self.d_acc = 0.0
            self.duration = 0.0
            self.t1 = self.t0
            return

        if t_j <= 1e-6:
            t_j = 0.0
            t_acc = min(v_max / a_max, math.sqrt(self.dist / a_max))
            a_eff = a_max
            v_peak = a_eff * t_acc
            d_acc = 0.5 * a_eff * t_acc * t_acc
            d_coast = max(0.0, self.dist - 2.0 * d_acc)
            t_coast = d_coast / v_peak if v_peak > 1e-9 else 0.0
            t_flat = t_acc
        else:
            if v_max < a_max * t_j:
                a_eff = v_max / t_j
                t_flat = 0.0
            else:
                a_eff = a_max
                t_flat = v_max / a_max - t_j
            t_acc = t_flat + 2.0 * t_j
            v_peak = a_eff * (t_flat + t_j)
            d_acc = 0.5 * v_peak * t_acc
            if 2.0 * d_acc <= self.dist:
                t_coast = (self.dist - 2.0 * d_acc) / v_peak
            else:
                t_coast = 0.0
                if self.dist >= 2.0 * a_max * t_j * t_j:
                    a_eff = a_max
                    t_flat = 0.5 * (-3.0 * t_j + math.sqrt(t_j * t_j + 4.0 * self.dist / a_max))
                else:
                    t_flat = 0.0
                    a_eff = self.dist / (2.0 * t_j * t_j)
                t_acc = t_flat + 2.0 * t_j
                v_peak = a_eff * (t_flat + t_j)
                d_acc = 0.5 * v_peak * t_acc

        self.t_j = t_j
        self.t_flat = t_flat
        self.t_acc = t_acc
        self.t_coast = t_coast
        self.a_eff = a_eff
        self.v_peak = v_peak
        self.d_acc = d_acc
        self.duration = 2.0 * t_acc + t_coast
        self.t1 = self.t0 + self.duration

    def _eval_accel_phase(self, u):
        """Evaluate (s, v, a) for u in [0, t_acc]."""
        a = self.a_eff
        tj = self.t_j
        tf = self.t_flat
        if tj <= 1e-9:
            return 0.5 * a * u * u, a * u, a
        v1 = 0.5 * a * tj
        s1 = (a * tj * tj) / 6.0
        if u <= tj:
            return (a * u * u * u) / (6.0 * tj), 0.5 * a * u * u / tj, a * u / tj
        if u <= tj + tf:
            tau = u - tj
            return s1 + v1 * tau + 0.5 * a * tau * tau, v1 + a * tau, a
        tau = u - (tj + tf)
        v2 = v1 + a * tf
        s2 = s1 + v1 * tf + 0.5 * a * tf * tf
        return (
            s2 + v2 * tau + 0.5 * a * tau * tau - (a * tau * tau * tau) / (6.0 * tj),
            v2 + a * tau - 0.5 * a * tau * tau / tj,
            a * max(0.0, 1.0 - tau / tj),
        )

    def eval_1d(self, t):
        """Return scalar (s, v, a) along leg at time t."""
        u = float(t) - self.t0
        if u <= 0.0 or self.duration <= 0.0:
            return 0.0, 0.0, 0.0
        if u >= self.duration:
            return self.dist, 0.0, 0.0
        if u <= self.t_acc:
            return self._eval_accel_phase(u)
        if u <= self.t_acc + self.t_coast:
            return self.d_acc + self.v_peak * (u - self.t_acc), self.v_peak, 0.0
        w = self.duration - u
        sw, vw, aw = self._eval_accel_phase(w)
        return self.dist - sw, vw, -aw

    def eval_ned(self, t):
        """Return ((dN, dE), (vN, vE), (aN, aE)) relative to home at time t."""
        s, v, a = self.eval_1d(t)
        dn, de = self.dir
        return (
            (self.p0[0] + dn * s, self.p0[1] + de * s),
            (dn * v, de * v),
            (dn * a, de * a),
        )


class ProfileTrajectory(object):
    """Sequence of SCurveLeg segments with holds between legs."""

    def __init__(self, legs, meta=None):
        self.legs = list(legs)
        self.meta = dict(meta or {})

    @property
    def end_time(self):
        return self.legs[-1].t1 if self.legs else 0.0

    def sample(self, elapsed):
        """Return ((dN, dE), (vN, vE), (aN, aE)) at airborne elapsed time s."""
        if not self.legs:
            return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
        t = float(elapsed)
        if t <= self.legs[0].t0:
            return self.legs[0].p0, (0.0, 0.0), (0.0, 0.0)
        for leg in self.legs:
            if t < leg.t0:
                return leg.p0, (0.0, 0.0), (0.0, 0.0)
            if leg.t0 <= t <= leg.t1:
                return leg.eval_ned(t)
        return self.legs[-1].p1, (0.0, 0.0), (0.0, 0.0)


def build_profile_trajectory(profile, duration_s=None, wp_speed=None, spin_e=16.0):
    """Build analytical ProfileTrajectory for cruise_alias, multizone_excursion, stop_go_accel, or corridor_yaw_spin.

    Returns None for hover/legacy profiles (faults, hover3m, posctl_hover, alt_mode_override).
    Coordinates are NED offsets (dN, dE) from home, aligned with Gazebo ENU (dE=x_enu, dN=y_enu).
    """
    dur = float(duration_s) if duration_s is not None else DEFAULT_DURATIONS.get(profile, 110.0)

    if profile == "cruise_alias":
        # indoor_white_floor: white floor patch ENU x in [1.8, 8.8], y in [-3.2, 3.2], facing +x East.
        # Outbound dE 0 -> 7.5 m, hold, then steady backward cruise vx_body = -0.80 m/s across [7.5 -> 0.0]
        # (over white floor patch at t_air ~19.95..26.60 s and ~46.95..53.60 s).
        v_cr = float(wp_speed) if (wp_speed is not None and wp_speed > 0.0) else 0.80
        legs = []
        t = 6.0
        # Pass 1
        l1 = SCurveLeg(t, (0.0, 0.0), (0.0, 7.5), v_max=v_cr, a_max=1.0, t_jerk=0.15)
        legs.append(l1)
        t = max(19.0, l1.t1 + 2.5)
        l2 = SCurveLeg(t, (0.0, 7.5), (0.0, 0.0), v_max=v_cr, a_max=1.0, t_jerk=0.15)
        legs.append(l2)
        # Pass 2 if duration accommodates it
        t = max(33.0, l2.t1 + 3.5)
        if t + 24.0 <= dur:
            l3 = SCurveLeg(t, (0.0, 0.0), (0.0, 7.5), v_max=v_cr, a_max=1.0, t_jerk=0.15)
            legs.append(l3)
            t = max(46.0, l3.t1 + 2.5)
            l4 = SCurveLeg(t, (0.0, 7.5), (0.0, 0.0), v_max=v_cr, a_max=1.0, t_jerk=0.15)
            legs.append(l4)
        return ProfileTrajectory(legs)

    if profile == "multizone_excursion":
        # indoor_multizone: 28.5 x 12.0 m clear lane ENU (0,0) -> (18,0) = NED (0,0) -> (0,18).
        # Outbound 0.35 m/s (verified against AutoMap extend_period_s=8 s, rmax=8 m: 7-8 frontier
        # updates, 0 misses, max_outage=0.17 s) with 2.5 s pauses; return at 0.55 m/s over extended map.
        v_ex = float(wp_speed) if (wp_speed is not None and wp_speed > 0.0) else 0.35
        stations = [(0.0, 4.0), (0.0, 8.0), (0.0, 12.0), (0.0, 16.0), (0.0, 18.0)]
        legs = []
        t = 8.0
        cur = (0.0, 0.0)
        for st_pt in stations:
            leg = SCurveLeg(t, cur, st_pt, v_max=v_ex, a_max=0.6, t_jerk=0.15)
            legs.append(leg)
            cur = st_pt
            t = leg.t1 + (4.0 if st_pt == stations[-1] else 2.5)
        # Return home over the already-extended map if time permits
        ret = SCurveLeg(t, cur, (0.0, 0.0), v_max=min(0.65, max(v_ex, 0.55)), a_max=0.6, t_jerk=0.15)
        if ret.t1 <= dur - 2.0:
            legs.append(ret)
        return ProfileTrajectory(legs)

    if profile == "stop_go_accel":
        # Alternating sharp 2.0-2.2 m/s^2 (within 1.5-2.5 m/s^2) stop-and-go bursts in obstacle-free
        # dE in [-2.8, +2.8] m, dN in [-2.2, +2.2] m box to strongly excite ~250 ms EV_vel lag.
        cycle = [
            ((0.0, 0.0), (0.0, 2.8), 1.8, 2.2),
            ((0.0, 2.8), (0.0, -2.8), 1.8, 2.2),
            ((0.0, -2.8), (0.0, 0.0), 1.8, 2.2),
            ((0.0, 0.0), (2.2, 0.0), 1.6, 2.0),
            ((2.2, 0.0), (-2.2, 0.0), 1.6, 2.0),
            ((-2.2, 0.0), (0.0, 0.0), 1.6, 2.0),
        ]
        legs = []
        t = 5.0
        hold_s = 1.2
        idx = 0
        cur = (0.0, 0.0)
        while True:
            p0, p1, vm, am = cycle[idx % len(cycle)]
            leg = SCurveLeg(t, p0, p1, v_max=vm, a_max=am, t_jerk=0.15)
            # Reserve time to return cleanly to home before duration_s
            ret_est = SCurveLeg(leg.t1 + hold_s, p1, (0.0, 0.0), v_max=1.6, a_max=2.0, t_jerk=0.15)
            if ret_est.t1 > dur - 3.0:
                if math.hypot(cur[0], cur[1]) > 0.05:
                    legs.append(SCurveLeg(t, cur, (0.0, 0.0), v_max=1.6, a_max=2.0, t_jerk=0.15))
                break
            legs.append(leg)
            cur = p1
            t = leg.t1 + hold_s
            idx += 1
        return ProfileTrajectory(legs)

    if profile == "corridor_yaw_spin":
        # Flight #7 (log27) in indoor_corridor_alias (ENU x in [-10, +30], y in [-2.2, +2.2]):
        # - Section A (rank=3 pilasters): ENU x in [-10.0, +7.0]
        # - Section B (rank=2 smooth corridor, rmax=8 m): verified band x in [+12.0, +24.0],
        #   pure zero-pilaster/zero-endwall core x in [+15.0, +22.0].
        # Fly (0,0) -> (0, spin_e=16.0), hold 2 s, perform stationary +353 deg yaw spin over 19.0 s
        # (18.58 deg/s = 0.324 rad/s > 0.25 rad/s belly yaw-blink threshold), settle 3 s, then execute
        # corridor-slide legs 16 -> 22 -> 13 m inside rank=2 before returning into rank=3 at 5.0 m.
        se = float(spin_e)
        v_cr = float(wp_speed) if (wp_speed is not None and wp_speed > 0.0) else 0.85
        v_slide = min(v_cr, 0.75)
        v_ret = min(v_cr, 0.80)
        legs = []
        t = 6.0
        l1 = SCurveLeg(t, (0.0, 0.0), (0.0, se), v_max=v_cr, a_max=0.8, t_jerk=0.15)
        legs.append(l1)
        spin_t0 = l1.t1 + 2.0
        spin_t1 = spin_t0 + 19.0
        t = spin_t1 + 3.0
        slide_hi = min(23.5, se + 6.0)
        slide_lo = max(12.5, se - 3.0)
        return_e = min(5.0, max(0.0, se - 11.0))
        l2 = SCurveLeg(t, (0.0, se), (0.0, slide_hi), v_max=v_slide, a_max=0.7, t_jerk=0.15)
        if l2.t1 <= dur - 2.0:
            legs.append(l2)
            t = l2.t1 + 1.5
            l3 = SCurveLeg(t, (0.0, slide_hi), (0.0, slide_lo), v_max=v_slide, a_max=0.7, t_jerk=0.15)
            if l3.t1 <= dur - 2.0:
                legs.append(l3)
                t = l3.t1 + 1.5
                l4 = SCurveLeg(t, (0.0, slide_lo), (0.0, return_e), v_max=v_ret, a_max=0.8, t_jerk=0.15)
                if l4.t1 <= dur - 2.0:
                    legs.append(l4)
        meta = {
            "spin_window": (spin_t0, spin_t1),
            "spin_deg": 353.0,
            "spin_pos_ned": (0.0, se),
            "slide_band_e": (slide_lo, slide_hi),
            "return_e": return_e,
        }
        return ProfileTrajectory(legs, meta=meta)

    return None


class AltModeOverrideTracker(object):
    """Pure-Python state machine verifying POSCTL -> ALTCTL (SA down) -> POSCTL mid-flight override.

    Tracks PX4 nav_state transitions across [t_start, t_end] (default 18.0-23.6 s, 5.6 s matching
    Flight #7 log27) and returns (cmd_main_mode_or_None, err_msg_or_None) on each tick.
    """

    def __init__(self, t_start=18.0, t_end=23.6, grace_s=3.0, min_altctl_s=None):
        self.t_start = float(t_start)
        self.t_end = float(t_end)
        if self.t_end <= self.t_start:
            raise ValueError("alt_override t_end must exceed t_start")
        self.grace_s = max(0.5, float(grace_s))
        win_len = self.t_end - self.t_start
        self.min_altctl_s = float(min_altctl_s) if min_altctl_s is not None else min(3.0, 0.5 * win_len)
        self.state = "pre_posctl"
        self.altctl_entered_t = None
        self.posctl_returned_t = None
        self.altctl_time_s = 0.0
        self.post_posctl_time_s = 0.0

    def step(self, elapsed, nav_state, dt):
        t = float(elapsed)
        ns = int(nav_state)
        dt = max(0.0, float(dt))

        if self.state == "pre_posctl":
            if t >= self.t_start:
                self.state = "wait_altctl"
                return PX4_MAIN_MODE_ALTCTL, None
            if ns != NAV_STATE_POSCTL:
                return None, "left POSCTL before ALTCTL window at t=%.2f s (nav_state=%d)" % (t, ns)
            return None, None

        if self.state == "wait_altctl":
            if ns == NAV_STATE_ALTCTL:
                self.altctl_entered_t = t
                self.altctl_time_s += dt
                self.state = "in_altctl"
                return None, None
            if ns != NAV_STATE_POSCTL:
                return None, "unexpected nav_state=%d while entering ALTCTL at t=%.2f s" % (ns, t)
            if t - self.t_start > self.grace_s:
                return None, "failed to enter ALTCTL within %.1f s (nav_state=%d)" % (self.grace_s, ns)
            return PX4_MAIN_MODE_ALTCTL, None

        if self.state == "in_altctl":
            if t >= self.t_end:
                self.state = "wait_posctl"
                return PX4_MAIN_MODE_POSCTL, None
            if ns == NAV_STATE_ALTCTL:
                self.altctl_time_s += dt
                return None, None
            return None, "left ALTCTL early at t=%.2f s (nav_state=%d)" % (t, ns)

        if self.state == "wait_posctl":
            if ns == NAV_STATE_POSCTL:
                self.posctl_returned_t = t
                self.post_posctl_time_s += dt
                self.state = "post_posctl"
                return None, None
            if ns != NAV_STATE_ALTCTL:
                return None, "unexpected nav_state=%d while returning to POSCTL at t=%.2f s" % (ns, t)
            if t - self.t_end > self.grace_s:
                return None, "failed to return to POSCTL within %.1f s (nav_state=%d)" % (self.grace_s, ns)
            return PX4_MAIN_MODE_POSCTL, None

        # post_posctl
        if ns != NAV_STATE_POSCTL:
            return None, "left POSCTL after ALTCTL recovery at t=%.2f s (nav_state=%d)" % (t, ns)
        self.post_posctl_time_s += dt
        return None, None

    def validate_complete(self):
        if self.state != "post_posctl" or self.posctl_returned_t is None:
            return False, "alt_mode_override incomplete (state=%s, altctl_s=%.2f)" % (
                self.state, self.altctl_time_s)
        if self.altctl_time_s < self.min_altctl_s:
            return False, "ALTCTL duration %.2f s < required %.2f s" % (
                self.altctl_time_s, self.min_altctl_s)
        return True, "ALTCTL %.2f s (entered %.2f s, POSCTL restored %.2f s, post %.2f s)" % (
            self.altctl_time_s, self.altctl_entered_t, self.posctl_returned_t, self.post_posctl_time_s)


def build_centered_manual_control(stamp_us, source_id=2):
    """Build centred ManualControlSetpoint field dict for PX4 POSCTL hands-off hover.

    PX4 SITL default COM_RC_IN_MODE=1 (MavLinkOnly) accepts data_source=SOURCE_MAVLINK_0 (2) on
    /fmu/in/manual_control_input. Neutral hover throttle in ManualControlSetpoint [-1, 1] is 0.0;
    roll=pitch=yaw=0.0 satisfies pos_supervisor.py's sticks_centred check (hypot(r,p)<0.08, |y|<0.08).
    """
    ts = max(0, int(stamp_us))
    return {
        "timestamp": ts,
        "timestamp_sample": ts,
        "valid": True,
        "data_source": int(source_id),
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "throttle": 0.0,
        "flaps": 0.0,
        "aux1": 0.0,
        "aux2": 0.0,
        "aux3": 0.0,
        "aux4": 0.0,
        "aux5": 0.0,
        "aux6": 0.0,
        "sticks_moving": False,
        "buttons": 0,
    }


def _versioned_topics(base, msg_cls, always_v1=True):
    """Return candidate PX4 uXRCE-DDS topic names covering v1.17 (_v1) and v1.18 (_v<MESSAGE_VERSION>)."""
    names = [base]
    if always_v1:
        names.append(base + "_v1")
    ver = int(getattr(msg_cls, "MESSAGE_VERSION", 0) or 0)
    if ver > 0:
        vn = "%s_v%d" % (base, ver)
        if vn not in names:
            names.append(vn)
    return tuple(names)


class SupervisorFlight(Node):
    def __init__(self, profile, alt, timeout_s, sim_time=True, world="indoor", model="x500_full",
                 duration=None, wind="", gusts="", pushes=None, yaw_turns=None, waypoints="", wp_speed=None,
                 wind_ramp_s=0.8, gust_ramp_s=0.6, spin_e=16.0, alt_override_window="18.0-23.6"):
        if not _HAS_ROS:
            raise RuntimeError("SupervisorFlight requires ROS 2 + px4_msgs (source scripts/env.sh)")
        super().__init__("supervisor_flight", parameter_overrides=[Parameter("use_sim_time", value=sim_time)])
        self.profile = profile
        self.alt = alt
        self.timeout_s = timeout_s
        if duration is not None:
            self.duration_s = float(duration)
        else:
            self.duration_s = DEFAULT_DURATIONS.get(profile, 110.0)
        self.wind_specs = parse_wind(wind)
        self.gust_specs = parse_gusts(gusts)
        if pushes is None:
            pushes = "32.0:0.8:2.5:90,41.0:0.8:2.5:0" if profile == "faults" else ""
        self.push_specs = parse_pushes(pushes)
        self.waypoints = parse_waypoints(waypoints)
        self.wp_speed = float(wp_speed) if wp_speed is not None else 0.6
        # Analytical trajectory for realism profiles (unless explicit --waypoints overrides it)
        self.profile_traj = (None if self.waypoints
                             else build_profile_trajectory(profile, duration_s=self.duration_s,
                                                           wp_speed=wp_speed, spin_e=spin_e))
        if yaw_turns is None:
            self.yaw_turn_specs = default_yaw_turns(profile, self.profile_traj)
        else:
            self.yaw_turn_specs = parse_yaw_turns(yaw_turns)
        self.uses_manual_rc = (profile in ("posctl_hover", "alt_mode_override"))
        self.alt_tracker = None
        if profile == "alt_mode_override":
            a_win, b_win = parse_window_pair(alt_override_window, default=(18.0, 23.6))
            self.alt_tracker = AltModeOverrideTracker(t_start=a_win, t_end=b_win)
        self._last_mode_cmd = None
        self._last_mode_cmd_t = -1e9
        self.wind_ramp_s = max(0.0, float(wind_ramp_s))
        self.gust_ramp_s = max(0.0, float(gust_ramp_s))
        self.gust_rng = np.random.default_rng(42)
        self._gust_cache = {}
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_mode = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.pub_sp = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
        self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
        self.pub_rc = None
        if self.uses_manual_rc:
            mc_ver = int(getattr(ManualControlSetpoint, "MESSAGE_VERSION", 0) or 0)
            mc_topic = "/fmu/in/manual_control_input" + (("_v%d" % mc_ver) if mc_ver > 0 else "")
            self.pub_rc = self.create_publisher(ManualControlSetpoint, mc_topic, qos)
        for name in _versioned_topics("/fmu/out/vehicle_local_position", VehicleLocalPosition):
            self.create_subscription(VehicleLocalPosition, name, self.on_pos, qos)
        for name in _versioned_topics("/fmu/out/vehicle_status", VehicleStatus):
            self.create_subscription(VehicleStatus, name, self.on_status, qos)

        self.pusher = None
        self.mass = (model_mass(model) if model_mass is not None else 2.8) or 2.8
        need_pusher = (profile == "faults" or bool(self.wind_specs) or bool(self.gust_specs) or bool(self.push_specs))
        if need_pusher and Pusher is not None:
            try:
                p = Pusher(world, "%s_0" % model)
                if p.connected(timeout=8.0):
                    self.pusher = p
                    self.get_logger().info("Gazebo pusher connected (%s_0 in %s, mass %.2f kg)" % (model, world, self.mass))
                else:
                    self.get_logger().warn("Gazebo pusher did not connect; pushes/wind skipped")
            except Exception as exc:
                self.get_logger().warn("Gazebo pusher unavailable: %s" % exc)

        self.pos = None
        self.status = None
        self.px4_off_us = 0.0
        self.px4_off_max = -1e18
        self.px4_off_n = 0
        self.ticks = 0
        self.phase = "wait_px4"
        self.phase_t0 = None
        self.t_air0 = None
        self.home = [0.0, 0.0]
        self.sp_xy = [0.0, 0.0]
        self.sp_vel = [0.0, 0.0]
        self.sp_acc = [0.0, 0.0]
        self.z0 = 0.0
        self.yaw0 = 0.0
        self.sp_yaw = 0.0
        self.active_wrench = (0.0, 0.0)
        self.last_logged_force = ""
        self.rc_pub_count = 0
        self.result = None
        self.create_timer(1.0 / RATE_HZ, self.tick)

    def clear_pusher(self):
        if self.pusher is not None:
            try:
                self.pusher.clear()
            except Exception:
                pass
        self.active_wrench = (0.0, 0.0)

    def set_wrench(self, fx_enu, fy_enu, label=""):
        if self.pusher is None:
            return
        if abs(fx_enu) < 1e-4 and abs(fy_enu) < 1e-4:
            if abs(self.active_wrench[0]) >= 1e-4 or abs(self.active_wrench[1]) >= 1e-4:
                self.pusher.clear()
                self.active_wrench = (0.0, 0.0)
                self.get_logger().info("wrench cleared (%s)" % label)
            return
        # ApplyLinkWrench /wrench/persistent appends wrenches rather than replacing,
        # and /wrench/clear runs after /wrench/persistent in the same step; send deltas.
        dfx = fx_enu - self.active_wrench[0]
        dfy = fy_enu - self.active_wrench[1]
        if abs(dfx) > 1e-3 or abs(dfy) > 1e-3:
            self.pusher.set(dfx, dfy, 0.0)
            self.active_wrench = (self.active_wrench[0] + dfx, self.active_wrench[1] + dfy)
            if label and label != self.last_logged_force:
                self.last_logged_force = label
                self.get_logger().info("wrench %s: (%.2f, %.2f) N" % (label, fx_enu, fy_enu))

    def _gust_vec(self, idx, step_idx, lo, hi, deg):
        key = (idx, step_idx)
        if key not in self._gust_cache:
            # Deterministic cyclic + jittered gust magnitude across [lo, hi]
            g_acc = lo + (hi - lo) * float(self.gust_rng.random())
            g_deg = deg if deg is not None else float((step_idx * 55 + 30) % 360)
            self._gust_cache[key] = (g_acc, g_deg)
        g_acc, g_deg = self._gust_cache[key]
        rad = math.radians(g_deg)
        return g_acc * self.mass * math.sin(rad), g_acc * self.mass * math.cos(rad), g_acc, g_deg

    def desired_wrench(self, elapsed):
        """Return (fx_enu, fy_enu, label) from pushes, sustained wind, and gusts."""
        fx, fy = 0.0, 0.0
        labels = []
        for idx, (a, b, acc, deg) in enumerate(self.push_specs):
            if a <= elapsed < b:
                rad = math.radians(deg)
                fx += acc * self.mass * math.sin(rad)
                fy += acc * self.mass * math.cos(rad)
                labels.append("push%d@%.0fdeg" % (idx + 1, deg))
        for idx, (a, b, acc, deg) in enumerate(self.wind_specs):
            if a <= elapsed < b:
                r = min(self.wind_ramp_s, 0.4 * max(b - a, 1e-6))
                if r > 1e-6:
                    if elapsed < a + r:
                        w_scale = _smooth_cos((elapsed - a) / r)
                    elif elapsed > b - r:
                        w_scale = _smooth_cos((b - elapsed) / r)
                    else:
                        w_scale = 1.0
                else:
                    w_scale = 1.0
                rad = math.radians(deg)
                fx += acc * self.mass * w_scale * math.sin(rad)
                fy += acc * self.mass * w_scale * math.cos(rad)
                labels.append("wind%d(%.2fm/s2@%.0fdeg)" % (idx + 1, acc, deg))
        for idx, (a, b, lo, hi, step_s, deg) in enumerate(self.gust_specs):
            if a <= elapsed < b:
                rg = min(self.gust_ramp_s, 0.4 * step_s, 0.4 * max(b - a, 1e-6))
                step_idx = int((elapsed - a) / step_s)
                dt_step = elapsed - (a + step_idx * step_s)
                fx1, fy1, g_acc, g_deg = self._gust_vec(idx, step_idx, lo, hi, deg)
                if rg > 1e-6 and dt_step < rg:
                    u = _smooth_cos(dt_step / rg)
                    if step_idx == 0:
                        fx0, fy0 = 0.0, 0.0
                    else:
                        fx0, fy0, _, _ = self._gust_vec(idx, step_idx - 1, lo, hi, deg)
                    gx = fx0 + u * (fx1 - fx0)
                    gy = fy0 + u * (fy1 - fy0)
                else:
                    gx, gy = fx1, fy1
                if rg > 1e-6 and elapsed > b - rg:
                    tail = _smooth_cos((b - elapsed) / rg)
                    gx *= tail
                    gy *= tail
                fx += gx
                fy += gy
                labels.append("gust%d.%d(%.2fm/s2@%.0fdeg)" % (idx + 1, step_idx, g_acc, g_deg))
        return fx, fy, "+".join(labels) if labels else "none"

    def on_pos(self, m):
        self.pos = m
        n_us = self.now_us()
        if n_us > 0 and getattr(m, "timestamp", 0) > 0 and self.px4_off_n < 100:
            self.px4_off_max = max(self.px4_off_max, float(m.timestamp) - float(n_us))
            self.px4_off_n += 1
            self.px4_off_us = self.px4_off_max

    def on_status(self, m):
        self.status = m

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def px4_now_us(self):
        return max(0, int(self.now_us() + self.px4_off_us))

    def command(self, cmd, p1=0.0, p2=0.0, p3=0.0):
        m = VehicleCommand()
        m.command = cmd
        m.param1, m.param2, m.param3 = float(p1), float(p2), float(p3)
        m.target_system = m.source_system = 1
        m.target_component = m.source_component = 1
        m.from_external = True
        m.timestamp = self.px4_now_us()
        self.pub_cmd.publish(m)

    def publish_centered_rc(self):
        if self.pub_rc is None:
            return
        d = build_centered_manual_control(
            self.px4_now_us(),
            source_id=getattr(ManualControlSetpoint, "SOURCE_MAVLINK_0", 2),
        )
        m = ManualControlSetpoint()
        m.timestamp = d["timestamp"]
        m.timestamp_sample = d["timestamp_sample"]
        m.valid = d["valid"]
        m.data_source = d["data_source"]
        m.roll = d["roll"]
        m.pitch = d["pitch"]
        m.yaw = d["yaw"]
        m.throttle = d["throttle"]
        m.flaps = d["flaps"]
        m.aux1 = d["aux1"]
        m.aux2 = d["aux2"]
        m.aux3 = d["aux3"]
        m.aux4 = d["aux4"]
        m.aux5 = d["aux5"]
        m.aux6 = d["aux6"]
        m.sticks_moving = d["sticks_moving"]
        m.buttons = d["buttons"]
        self.pub_rc.publish(m)
        self.rc_pub_count += 1

    def publish_sp(self):
        mode = OffboardControlMode()
        mode.position = True
        mode.timestamp = self.px4_now_us()
        self.pub_mode.publish(mode)
        sp = TrajectorySetpoint()
        sp.position = [float(self.sp_xy[0]), float(self.sp_xy[1]), float(self.z0 - self.alt)]
        sp.velocity = [float(self.sp_vel[0]), float(self.sp_vel[1]), 0.0]
        sp.acceleration = [float(self.sp_acc[0]), float(self.sp_acc[1]), 0.0]
        sp.yaw = float(self.sp_yaw)
        sp.timestamp = self.px4_now_us()
        self.pub_sp.publish(sp)

    def tick(self):
        self.ticks += 1
        if self.ticks / RATE_HZ > self.timeout_s:
            self.clear_pusher()
            self.result = (False, "timed out in phase %s" % self.phase)
            return
        if self.pos is None or self.status is None:
            return
        if self.phase == "wait_px4":
            self.home = [float(self.pos.x), float(self.pos.y)]
            self.sp_xy = list(self.home)
            self.sp_vel = [0.0, 0.0]
            self.sp_acc = [0.0, 0.0]
            self.z0 = float(self.pos.z)
            self.yaw0 = float(self.pos.heading)
            self.sp_yaw = self.yaw0
            self.phase = "arming"
            self.get_logger().info("home=(%.2f, %.2f) z0=%.2f yaw0=%.1f deg" % (
                self.home[0], self.home[1], self.z0, math.degrees(self.yaw0)))

        # In posctl_hover / alt_mode_override, stream centred sticks at 20 Hz (>= 10 Hz) from startup
        if self.uses_manual_rc and self.phase != "landing":
            self.publish_centered_rc()

        in_manual_flight = (self.uses_manual_rc and self.phase == "flying")
        if self.phase != "landing" and not in_manual_flight:
            self.publish_sp()

        armed = self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        offboard = self.status.nav_state == getattr(VehicleStatus, "NAVIGATION_STATE_OFFBOARD", NAV_STATE_OFFBOARD)
        posctl = self.status.nav_state == getattr(VehicleStatus, "NAVIGATION_STATE_POSCTL", NAV_STATE_POSCTL)
        alt_now = self.z0 - float(self.pos.z)

        if self.phase == "arming":
            if armed and offboard:
                self.phase = "climbing"
                self.get_logger().info("phase -> climbing")
            elif self.ticks % int(2 * RATE_HZ) == 0:
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, PX4_MAIN_MODE_OFFBOARD)
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1)
        elif self.phase == "climbing":
            if not armed:
                self.result = (False, "disarmed during climb")
                return
            if abs(alt_now - self.alt) < 0.25:
                if self.uses_manual_rc:
                    self.phase = "enter_posctl"
                    self.phase_t0 = self.now_s()
                    self.get_logger().info("phase -> enter_posctl (settling before POSCTL switch)")
                else:
                    self.t_air0 = self.now_s()
                    self.phase = "flying"
                    self.get_logger().info("phase -> flying (%s, dur=%.1fs) at t=%.2f s" % (
                        self.profile, self.duration_s, self.t_air0))
        elif self.phase == "enter_posctl":
            if not armed:
                self.result = (False, "disarmed before POSCTL switch")
                return
            if posctl:
                self.t_air0 = self.now_s()
                self.phase = "flying"
                self.get_logger().info("phase -> flying (%s, nav_state=%d, dur=%.1fs) at t=%.2f s" % (
                    self.profile, self.status.nav_state, self.duration_s, self.t_air0))
                return
            settle_s = self.now_s() - (self.phase_t0 or self.now_s())
            if settle_s >= 1.5 and self.ticks % int(RATE_HZ) == 0:
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, PX4_MAIN_MODE_POSCTL, 0)
        elif self.phase == "flying":
            if not armed:
                self.clear_pusher()
                self.result = (False, "disarmed in air")
                return
            elapsed = self.now_s() - self.t_air0
            if self.profile == "posctl_hover":
                if not posctl:
                    self.clear_pusher()
                    self.result = (False, "left POSCTL in air (nav_state=%d)" % self.status.nav_state)
                    return
            elif self.profile == "alt_mode_override":
                prev_st = self.alt_tracker.state
                cmd_mode, err = self.alt_tracker.step(elapsed, int(self.status.nav_state), 1.0 / RATE_HZ)
                if self.alt_tracker.state != prev_st:
                    self.get_logger().info("alt_mode_override: %s -> %s at t=%.2f s (nav_state=%d)" % (
                        prev_st, self.alt_tracker.state, elapsed, int(self.status.nav_state)))
                if err is not None:
                    self.clear_pusher()
                    self.result = (False, err)
                    return
                if cmd_mode is not None and (cmd_mode != self._last_mode_cmd or elapsed - self._last_mode_cmd_t >= 0.5):
                    self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, cmd_mode, 0)
                    self._last_mode_cmd = cmd_mode
                    self._last_mode_cmd_t = elapsed
            elif not offboard:
                self.clear_pusher()
                self.result = (False, "left offboard in air (nav_state=%d)" % self.status.nav_state)
                return

            # Analytical smooth trajectory (cruise_alias, multizone_excursion, stop_go_accel, corridor_yaw_spin)
            if self.profile_traj is not None:
                (dn, de), (vn, ve), (an, ae) = self.profile_traj.sample(elapsed)
                self.sp_xy = [self.home[0] + dn, self.home[1] + de]
                self.sp_vel = [vn, ve]
                self.sp_acc = [an, ae]
            # Explicit waypoints override (smoothly move sp_xy at wp_speed toward latest active target)
            elif self.waypoints:
                target = list(self.home)
                for wt, dn, de in self.waypoints:
                    if elapsed >= wt:
                        target = [self.home[0] + dn, self.home[1] + de]
                dx = target[0] - self.sp_xy[0]
                dy = target[1] - self.sp_xy[1]
                dist = math.hypot(dx, dy)
                step = self.wp_speed / RATE_HZ
                if dist <= step:
                    self.sp_xy = target
                    self.sp_vel = [0.0, 0.0]
                elif dist > 1e-6:
                    self.sp_xy = [self.sp_xy[0] + dx / dist * step, self.sp_xy[1] + dy / dist * step]
                    self.sp_vel = [dx / dist * self.wp_speed, dy / dist * self.wp_speed]
                self.sp_acc = [0.0, 0.0]

            # Pusher (pushes + wind + gusts)
            if self.pusher is not None:
                fx, fy, lbl = self.desired_wrench(elapsed)
                self.set_wrench(fx, fy, lbl)

            # Yaw turns
            if self.yaw_turn_specs:
                self.sp_yaw = eval_yaw_turns(elapsed, self.yaw0, self.yaw_turn_specs)

            if elapsed >= self.duration_s:
                if self.alt_tracker is not None:
                    ok_alt, msg_alt = self.alt_tracker.validate_complete()
                    if not ok_alt:
                        self.clear_pusher()
                        self.result = (False, msg_alt)
                        return
                    self.get_logger().info("alt_mode_override verified: %s" % msg_alt)
                self.clear_pusher()
                self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.phase = "landing"
                self.get_logger().info("phase -> landing after %.1f s" % elapsed)
        elif self.phase == "landing":
            if not armed:
                self.clear_pusher()
                self.result = (True, "completed profile %s and landed cleanly" % self.profile)


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=PROFILES, default="faults")
    ap.add_argument("--world", default="indoor")
    ap.add_argument("--model", default="x500_full")
    ap.add_argument("--alt", type=float, default=1.5)
    ap.add_argument("--duration", type=float, default=None,
                    help="airborne duration s (default: faults 110, hover3m 180, cruise_alias 60, "
                         "posctl_hover 70, multizone_excursion 120, stop_go_accel 65, "
                         "corridor_yaw_spin 95, alt_mode_override 50)")
    ap.add_argument("--wind", default="", help='sustained wind "A-B:ACC:DEG[,...]" (compass deg: 0=N, 90=E)')
    ap.add_argument("--gusts", default="", help='gusty wind "A-B:MIN-MAX[:STEP_S[:DEG]][,...]"')
    ap.add_argument("--pushes", default=None, help='impulses "T:DUR:ACC:DEG[,...]" ("" disables defaults)')
    ap.add_argument("--yaw-turns", default=None, help='yaw turns "A-B:DEG[,...]" ("" disables defaults)')
    ap.add_argument("--waypoints", default="", help='NED offsets "T:dN,dE;..." from home (overrides profile path)')
    ap.add_argument("--wp-speed", type=float, default=None,
                    help="m/s waypoint/cruise speed (default 0.6 waypoints, 0.80 cruise_alias, "
                         "0.35 multizone_excursion, 0.85 corridor_yaw_spin)")
    ap.add_argument("--spin-e", type=float, default=16.0,
                    help="m NED East station for corridor_yaw_spin stationary +353 deg spin (default 16.0)")
    ap.add_argument("--alt-override-window", default="18.0-23.6",
                    help='s airborne window "A-B" for alt_mode_override ALTCTL (SA down, default "18.0-23.6")')
    ap.add_argument("--wind-ramp", type=float, default=0.8, help="s, raised-cosine wind onset/release ramp")
    ap.add_argument("--gust-ramp", type=float, default=0.6, help="s, raised-cosine gust transition/release ramp")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--sim-time", action="store_true")
    return ap


def main():
    a = build_arg_parser().parse_args()
    if not _HAS_ROS:
        raise RuntimeError("supervisor_flight.py requires ROS 2 + px4_msgs (source scripts/env.sh)")

    rclpy.init()
    node = SupervisorFlight(
        a.profile, a.alt, a.timeout, a.sim_time,
        world=a.world, model=a.model, duration=a.duration,
        wind=a.wind, gusts=a.gusts, pushes=a.pushes,
        yaw_turns=a.yaw_turns, waypoints=a.waypoints, wp_speed=a.wp_speed,
        wind_ramp_s=a.wind_ramp, gust_ramp_s=a.gust_ramp,
        spin_e=a.spin_e, alt_override_window=a.alt_override_window,
    )
    try:
        while rclpy.ok() and node.result is None:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.clear_pusher()
    ok, msg = node.result if node.result else (False, "interrupted")
    print(("PASS: " if ok else "FAIL: ") + msg, flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
