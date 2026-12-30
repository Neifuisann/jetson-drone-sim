"""Transport-free PX4 v1.18 RTH & Precision Landing controller.

Pure Python 3.6 + NumPy. Exercise with:
  python3 scripts/rth_checks.py
  OPENBLAS_NUM_THREADS=1 python3 scripts/rth_test.py --out /tmp/rth-offline

Design rationale (2026-12-16):
- Swept vehicle radius 0.40 m + 0.80 m clearance = 1.20 m standoff (soft A*
  cost out to 1.65 m) so returns clear obstacles with >= 0.70 m gap even under
  0.20 s velocity lag and EKF drift.
- Yaw rate capped at 0.244 rad/s (14 deg/s) so OpenVINS VIO keeps tracking
  during turns, and the vehicle turns to face travel legs so the forward D430
  depth cone sweeps low obstacles (tables) ahead of motion.
  Since 2026-12-23 it flies while it turns over ground the camera has already
  seen (SeenGround, fly_while_turning); unseen ground still needs the nose first.
- Two-layer navigation:
  1. Outbound safe breadcrumb retracing with live line-of-sight shortcutting.
  2. Sparse timestamped 2D occupancy map (0.20 m cells, 30 s decay, forward
     depth cells protected from 2D lidar over-the-top erasure) + stamped
     distance-field A* detouring + dead-end detection (backtrack, climb-over
     ONLY if overhead=True, else safe hold + pilot alert).
  3. 20 Hz swept-corridor reactive safety shield: never advances into unknown
     (65535) forward sectors or closer than standoff_m.
- Precision landing (3-tier policy, no low hover without an AprilTag pad):
  1. Tier 1 (A3 nested pad IDs 45/16/23 locked): precision visual descent to
     0.30 m -> PX4 AUTO_LAND. Losing an established lock freezes descent and
     holds after 2.0 s (never silently downgrades).
  2. Tier 2 (No pad after 4.0 s -> takeoff lidar-map fallback): center XY at
     >= 0.60 m safe optical-flow height (tol 0.15 m) and commit directly to
     continuous AUTO_LAND at 0.60 m (zero low-altitude ground-effect hover).
  3. Tier 3 (No pad & no map, allow_clear_home_land=True): if all 72 bins are
     known & >= 1.20 m clear, h >= 0.50 m, and |home_vec| <= 0.30 m, center at
     >= 0.60 m and commit straight to continuous AUTO_LAND on EKF home; if any
     bin is unknown/obstructed or allow_clear_home_land=False, hold safely.
  4. Range discontinuity > 0.12 m during descent: 0.30 m recovery climb ONLY
     with overhead=True (else immediate hold).
- Persistent arming-time HomeStore, safe BreadcrumbTrail, and PX4 v1.18
  RthHandoverGate (20 Hz 2.0 s pre-stream -> DO_SET_MODE(1,6) -> pilot/SB
  takeover cancel). Never arms the FC; live DDS publishing belongs solely to
  offboard_exec.py.
"""
import collections
import heapq
import json
import math
import os
import threading
import time
import numpy as np

from nav_primitives import (
    ActivePerceptionYaw,
    CbfQpSafetyFilter,
    EgoBsplineOptimizer,
    LidarBystanderTracker,
    OrcaDynamicFilter,
    SmoothVelocityFilter,
    vec_norm,
)

UNKNOWN_CM = 65535
NB = 72

RTH_DEFAULTS = {
    'swept_radius_m': 0.40,
    'standoff_m': 1.20,
    'plan_margin_m': 0.16,
    'soft_standoff_m': 1.85,
    'min_standoff_m': 1.04,
    'side_relief': True, 'side_floor_m': 1.00,   # _side_relief(): a wall beside the way does not brake, down to this distance
    # Way back along the breadcrumbs: a wall seen at a shallow angle is marked up to 0.5 m inside a 3 m corridor. When no plan
    # keeps min_standoff_m, or only one that is a long way round, try these margins too. The first squeeze_near_m must still keep
    # 0.92 m, and the 20 Hz shield does not change: it is the far marks that may be wrong (2026-12-23, as in mission_nav.py).
    'squeeze_margins_m': (0.80, 0.70),
    'squeeze_near_m': 2.0,
    # 0.55 / 0.48 until flight #17 (2026-12-23), which flew at the cap nearly all the way home. Up to 1.0 m/s flown by hand the EKF
    # rejects no more VIO or lidar fixes than at 0.5. Simulated in the room: 45 -> 37 s, same distance to walls (1.08 m); a person
    # who appears 1.6 m ahead is passed at 1.11 m (1.20 m at 0.55). 1.0 saves 2 s more; offboard_exec.py stops at 0.85 anyway.
    'cruise_speed_ms': 0.85,
    'detour_speed_ms': 0.70,
    'retrace_speed_ms': 0.85,
    'land_xy_speed_ms': 0.14,
    'max_accel_xy_ms2': 1.20,
    'climb_speed_ms': 0.20,
    'descend_speed_ms': 0.16,
    # No position source but belly velocity feeds the EKF (offboard_exec vel_aid_max_s, 2026-12-22): turn and fly on at
    # these limits instead of freezing. 0.5 x yaw_rate_max_rads = 7 deg/s.
    'vel_aided_speed_ms': 0.30,
    'vel_aided_yaw_scale': 0.5,
    'yaw_rate_max_rads': 0.244,
    'cruise_height_m': 1.05,
    'land_handoff_h_m': 0.30,
    'fallback_land_handoff_h_m': 0.60,
    'fallback_min_hover_h_m': 0.55,
    'fallback_center_tol_m': 0.15,
    'fallback_center_timeout_s': 8.0,
    'map_max_offset_m': 1.50,
    'spot_verify_s': 0.10,
    'clear_home_max_err_m': 0.30,
    'clear_home_min_h_m': 0.50,
    'allow_clear_home_land': True,
    'acquire_timeout_s': 4.0,
    'pad_lost_timeout_s': 2.0,
    'map_lost_timeout_s': 1.5,
    # A sheet further from the drone than this is no fix. The same number as the gate for our own sheet (offboard_exec.py takes it from here).
    'pad_max_offset_m': 2.5,
    'range_jump_m': 0.12,
    'recover_climb_m': 0.30,
    'recover_timeout_s': 1.6,
    'grid_res_m': 0.20,
    'grid_ttl_s': 30.0,
    'replan_period_s': 0.45,
    'block_hold_s': 2.0,
    # Landing spot: a sector that is unknown now counts as clear when it was measured clear this long ago or less and the drone has hardly moved.
    # After spot_wait_long_s of waiting the longer time counts. 2026-12-24 (first flight): a loose lidar wire damaged up to 68 % of the packets.
    # All 72 sectors were never known in the same tick for long, RTH held for good in the first tick over home and hovered there for 110 s.
    'spot_mem_s': 5.0, 'spot_mem_long_s': 15.0, 'spot_wait_long_s': 10.0, 'spot_mem_move_m': 0.40,
    # Something is really there: wait this long (a person walks away), then hold for good as before. No wait when only the depth memory knows
    # it (a low table behind the drone): that memory ends after grid_ttl_s and the drone would then land on the table.
    'spot_block_hold_s': 15.0,
    # Only sight is missing: after this long turn slowly, so that a side the drone cannot see from this heading is seen from another one
    'spot_turn_after_s': 3.0,
    # No detour found: hover, look 50 deg to both sides and plan again this long before holding for good. It was
    # block_hold_s until 2026-12-23: in SITL RTH then hovered for ever 57 m from home at a bend that was open a few seconds
    # later. Longer than grid_ttl_s, so marks of somebody who has left run out first. Climbing over still starts after 2 s.
    'dead_end_patience_s': 34.0,
    'crumb_skip_after_s': 8.0, 'crumb_skip_m': 3.0, 'crumb_skip_max_m': 9.0,   # no progress: aim 3 m further along, at most 9 m
    'stagnation_timeout_s': 36.0,
    # Home blocked: an obstacle closer to home than min_standoff_m (the planner's smallest radius) makes home
    # unreachable. Fly to the nearest point within home_blocked_r_max_m of home that is >= standoff_m + 0.05 m
    # from everything, wait home_blocked_wait_s there (a person may walk away), then hold. Before (flight #9
    # replay 2026-12-19, box 1.0 m from home): 16 m of wandering for 77 s, 1.2 m past home, hold 2.8 m out.
    'home_blocked_wait_s': 8.0,
    # Enter only after home stayed blocked this long, leave only once clear by min_standoff_m + this margin:
    # flight #8's pad had cells at 1.00-1.08 m and the state flickered every few ticks without it.
    'home_blocked_enter_s': 1.0,
    # Home is judged only from this close. SITL 2026-12-23: a return 7.8 m away (at 1.1 m height 8 deg of tilt puts the lidar on
    # the floor there) lay 0.7 m from home, and RTH gave up 8.6 m out. A real thing at home is seen again from here.
    'home_blocked_judge_m': 4.0,
    # --- Flight #10 (2026-12-19, sess259, first live RTHs) -----------------------------------------------------------
    # Cruise at the higher of the requested height and the height RTH starts at (capped): flown at 1.2 m with 1.05 m
    # requested, RTH first sank to 1.05 m. Translation already waits until the height is reached (|vz| < 0.08 m/s),
    # so RTH climbs (and turns) in place before it flies. No upward sensor: the cap keeps it off a ceiling.
    'keep_higher_cruise': True,
    'max_cruise_height_m': 2.5,
    # Within this distance of home keep the current heading and slide (lidar is 360 deg): facing a target 0.3-0.5 m
    # away made the yaw chase the bearing of a wandering estimate, a ~200 deg spin over home in RTH 2.
    'near_home_hold_yaw_m': 1.0,
    'near_home_speed_ms': 0.30,
    # False = no pad camera feeds RTH (offboard_node on the drone, 2026-12): skip the 'align' turn to the take-off
    # heading and the acquire_timeout_s pad wait. Both only serve the pad; the 120 deg align turn over home cost
    # 9 s and the VIO features that then put RTH 3 into a 19 s HOLDING. offboard_exec sets it each tick.
    'pad_available': True,
    # Tier 3 (clear spot, no pad): descend under RTH control, centred on home and checking the spot, down to
    # tier3_handoff_h_m, then hand over to PX4 Auto.Land (0.30 m/s, MPC_LAND_SPEED on the Kakute).
    'tier3_handoff_h_m': 0.70,
    'tier3_descend_speed_ms': 0.50,
    # Home blocked and no 0.10 m of progress toward the wait spot for this long: hold where it is. Flight #9 room
    # replay, box 1.0 m from home on the far side of a 2 m gap: it sat 2.7 m out for the full 36 s
    # stagnation_timeout_s before holding.
    'home_blocked_stuck_s': 12.0,
    # Close enough: within home_near_m of home (the Tier 3 clear-spot landing accepts <= 0.30 m) with no progress
    # for home_near_settle_s counts as arrived. An obstacle 1.05-1.15 m from home kept the shield from getting
    # within home_reach_m (0.12 m): it sat 0.15-0.18 m out until the 36 s stagnation hold (2026-12-19).
    'home_near_m': 0.30,
    'home_near_settle_s': 3.0,
    # Release home_blocked only once clearance genuinely exceeds standoff_m (1.28 m > 1.20 m) so a box right at
    # 1.00-1.04 m never chatters out of home_blocked on sparse 5-deg lidar jitter (Handover #8, 2026-12-19).
    'home_blocked_exit_margin_m': 0.24,
    'home_blocked_r_max_m': 2.6,
    # --- Flight #11 (2026-12-19) Perception-Aware Yaw & Local Escape -------------------------------------------------
    # Handover #2: immediately freeze RTH turn (zero yaw slew) whenever position source degrades to holdover/none/land
    # (eliminates the 94 deg blind spin in Flight #11 RTH 2), resuming smoothly when vio/lidar returns.
    'freeze_yaw_on_pos_loss': True,
    # Perception-aware yaw scheduling (PAMPC Falanga IROS 2018; Zhang & Scaramuzza T-RO 2019; RAPTOR Zhou T-RO 2021):
    # dynamically throttle yaw rate when VIO quality < yaw_q_high or tracked features < yaw_feat_high, and prefer
    # lateral crabbing (zero yaw slew) inside the +-38 deg forward D430 depth cone when direct corridor is clear.
    'perception_aware_yaw': True,
    'yaw_q_high': 75,
    'yaw_q_low': 50,
    'yaw_feat_high': 9,
    'yaw_feat_low': 6,
    'yaw_min_scale': 0.35,
    'crab_max_yaw_err_rad': math.radians(38.0),
    'crab_speed_ms': 0.50,
    # EGO-Planner (Zhou et al. RA-L 2021) ESDF-free repulsive gradient waypoint nudging + DWA tangential local glide
    # around tight detour corners / S-bends (strictly enforcing >= standoff_m clearance).
    'ego_smooth_iters': 2,
    'ego_max_nudge_m': 0.35,
    'dwa_glide_enabled': True,
    # Unified nav_primitives (CBF-QP, ORCA dynamic avoidance, jerk-limited smoother, active perception).
    'use_cbf_shield': True,
    'use_dynamic_orca': True,
    'use_smooth_vel_filter': True,
    'max_jerk_xy_ms3': 3.50,
    'cbf_gamma': 1.15,
    'cbf_gamma_rec': 0.85,
    'obs_delay_s': 0.25,
    'orca_dyn_margin_m': 0.50,
    'orca_time_horizon_s': 2.8,
    'orca_wall_yield_m': 0.72,
    'orca_evade_speed_ms': 1.00,
    'byst_min_speed_ms': 0.45,
    'tex_yaw_high': 30.0,
    'tex_speed_high': 22.0,
    'info_bias_enabled': True,
    # Opt-in precision-pad guidance: skip blind take-off-heading align turn before a pad is seen (prevents Flight #10
    # 120-deg over-home yaw spin from breaking VIO when flying with gated opt-in pad guidance).
    'pad_skip_align_without_lock': False,
    'climb_over_timeout_s': 12.0,
    'align_timeout_s': 25.0,
    'max_climb_over_h_m': 2.20,
    'climb_over_step_m': 0.80,
    'breadcrumb_wall_reach_m': 0.60,   # reach of a breadcrumb that lies closer than standoff_m to a wall
    'breadcrumb_reach_m': 0.35,
    # The position drifts 1-3 % of the way, so after a long flight the breadcrumb line lies beside the drone, maybe in a
    # wall. Then it aims this share of the way flown since the crumb was laid (at most ahead_max) further along the line
    # than the crumb it is level with. On ways shorter than 9 m nothing changes (2026-12-23).
    'breadcrumb_reach_pct': 0.02,
    'breadcrumb_ahead_max_m': 1.6,
    # Further from the line than this: not drift, go to the crumb itself. Grows with the way flown since the crumb was laid
    # (SITL 2026-12-23: 2.8 m beside it after 190 m, RTH turned round for a crumb behind it and held 28 m from home).
    'breadcrumb_drift_max_m': 2.5,
    'breadcrumb_drift_max_pct': 0.03,
    'breadcrumb_drift_cap_m': 5.0,
    'detour_reach_m': 0.28,
    'home_reach_m': 0.12,
    'height_reach_m': 0.12,
    'face_yaw_tol_rad': 0.15,
    'move_yaw_tol_rad': 0.34,
    'retrace_yaw_tol_rad': math.radians(75.0),
    'align_yaw_tol_rad': 0.06,
    'center_tol_m': 0.07,
    'soft_weight': 4.0,
    'max_expansions': 3500,
    'plan_horizon_m': 10.0,
    # Second look when no way was found: the normal search sees 4 m to each side, so an 8 m wide wall was "route blocked" (2026-12-24).
    # 140 cells = 28 m. Up to 9000 cells, about 0.6 s on the Nano on the worker thread, while the drone hovers.
    # 0 = off; not used where it may climb over, and no longer than wide_look_s without getting nearer home than at its start.
    'wide_look_s': 30.0,
    'wide_pad_m': 9.0,
    'wide_max_cells': 140,
    'wide_max_expansions': 9000,
    'wide_max_extra_m': 12.0,       # no way that much longer than straight: the battery check did not count it. A 16 m wall 4 m ahead: 11 m
    # Background A* (2026-12-19). On the Jetson Nano with VIO running (load ~7) one step() took up to
    # 0.68 s on the sess257 sensor stream and 0.91 s in clutter (p50 84 ms), all of it in plan(): a failed
    # plan runs 4 attempts x 3500 expansions. offboard_node steps RTH inside its single 20 Hz rclpy timer,
    # so setpoints and obstacle intake stalled for up to 0.9 s against PX4's 1.0 s COM_OF_LOSS_T.
    # async_plan=True runs plan_with_fallbacks() on a worker thread: step() submits a request and keeps
    # flying a still-clear leg (or hovers when the leg is blocked) until the result is back. A result is used
    # only if it was planned from within plan_accept_m of where the drone is now and for the same target.
    # Off by default so offline and SITL tests stay deterministic; offboard_node.py turns it on.
    'async_plan': False,
    'plan_accept_m': 0.60,
    # Lidar home snapshot (home_anchor.py, 2026-12-21). Flight #12 RTH 3 (sess261/log102) handed off to Auto.Land
    # 0.19 m from EKF home and landed ~1.1 m from the take-off spot. pos_supervisor matches return scans
    # to the scans taken while hovering after take-off and publishes the EKF error; offboard_exec passes it as
    # obs['home_shift'] (N, E m) and RTH aims at home + shift. Frozen once the Tier 3 descent starts.
    'home_shift_max_m': 3.00,      # offboard_exec passes at most 1.6 m from the home picture, 3 m from the pictures of the way out
    # In 'acquire' (before descending) with home farther than this: back to 'return' and fly there at cruise
    # speed. Tier 3 lands only within clear_home_max_err_m (0.30 m) and centring creeps at land_xy_speed_ms
    # (0.14 m/s), so a 1.2 m correction arriving on arrival would otherwise stop with 'no pad or map' (hold).
    'home_reshift_m': 0.35,
    # While the snapshot is matching but not locked (obs['home_pending']), wait in 'acquire' this long before
    # the Tier 3 descent. Flight #12 RTH 2 locked 2.4 s after arrival (0.37 m correction), RTH 3 at arrival.
    'home_anchor_wait_s': 3.0,
    'home_shift_deadband_m': 0.08,
    # The map says the EKF is further off than this and the EKF has not taken it yet (obs['map_owed_m']): stay over home, at most
    # map_owed_wait_s in all. Flight #17 (2026-12-23) began its descent with 1.7 m owed and landed 1.2-1.5 m off.
    'map_owed_max_m': 0.30,
    # Pad guidance on, no sheet in view from home, and home may be further off than this (obs['pos_err_m']): turn once on the spot before
    # landing without it. The belly picture reaches 1.48 m per metre of height to the sides and 0.61 m ahead and behind, so a turn
    # shows the whole disc. 15 deg/s: VIO loses its features above 15-30 deg/s. A full circle, not the 200 deg that would do: it ends at the
    # heading where all sectors were known clear, else the landing check stops (SITL sitl_home_drift, 2026-12-24).
    'pad_search_err_m': 0.70,
    'pad_search_turn_deg': 360.0,
    'pad_search_rate_deg_s': 15.0,
    'pad_search_max_s': 60.0,    # from the first tick of the turn, ways back to home included; two full turns take 48 s
    'map_owed_wait_s': 15.0,
    # Fly while turning (2026-12-23). RTH stood still until the nose pointed along the way, so that the depth camera leads:
    # 52 s in the 4 RTHs of 18:49-18:55 at 14 deg/s. For most of that time the camera had already seen the ground ahead. Over
    # ground it has seen clear, or the drone has flown over (SeenGround), RTH now moves with any heading at fly_turn_speed_ms or
    # more, and turns on the way. Ground nobody has looked at still needs the nose first. False = as before.
    'fly_while_turning': True,
    'fly_turn_speed_ms': 0.40,
    'seen_look_m': 1.20,         # this far ahead must have been seen (0.40 m/s stops within 0.3 m)
    # Aim the nose this far along the way, not at the next waypoint: one 0.26 m away swung the heading 100 deg and held RTH 3
    # for 5 s.
    'yaw_lookahead_m': 1.50,
    # Go on at this speed, if the lidar sees the way clear, for at most this long while the planner works.
    'plan_coast_ms': 0.30,
    # A new plan that turns back and is much longer than the last one must stay the only way this long. In a 2.24 m gap single
    # noisy scans closed the way for a moment, and RTH went back and forth in front of it for 60 s (SITL 2026-12-23).
    'turn_back_wait_s': 1.5,
    'plan_coast_s': 0.60,
}

# Precompute 72 unit-bin angles in body FRD (bin 0 ahead, CW positive).
# RealSense D430 horizontal FOV is 87 deg (+-43.5 deg).
_BIN_ANGLES = np.arange(NB, dtype=np.float64) * (math.pi / 36.0)
_DEPTH_CONE_MASK = ((_BIN_ANGLES <= math.radians(44.0)) | (_BIN_ANGLES >= math.radians(316.0))).tolist()


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def limit(v, speed):
    n = vec_norm(v)
    if n <= 1e-9 or speed <= 0.0:
        return np.zeros_like(v, dtype=np.float64)
    return np.asarray(v, dtype=np.float64) * min(1.0, float(speed) / n)


def corridor_clearance(dirs, bins, clear, u, standoff):
    """Exact swept-circle distance along unit direction u before hitting a bin.

    Returns (s_max_m, blocked_by_unknown). Any UNKNOWN (65535) bin inside the
    forward cone (along > 0.85, ~32 deg) forces s_max = 0.0 so the vehicle
    never advances blindly into an unmeasured sector.
    """
    along = dirs.dot(u)
    unk = (bins == UNKNOWN_CM)
    if (unk & (along > 0.85)).any():
        return 0.0, True
    # All 72 bins at once and one selection: cheaper than selecting twice
    perp = np.abs(dirs[:, 0] * u[1] - dirs[:, 1] * u[0]) * clear
    tube = np.flatnonzero((along > 0.01) & (perp < standoff) & ~unk)
    if not tube.size:
        return 8.0, False
    pt = perp[tube]
    s_vals = clear[tube] * along[tube] - np.sqrt(np.maximum(0.0, standoff * standoff - pt * pt))
    return float(s_vals.min()), False


def unknown_ahead(dirs, bins, u):
    """The second value of corridor_clearance() alone."""
    return bool(((bins == UNKNOWN_CM) & (dirs.dot(u) > 0.85)).any())


def corridor_clearance_multi(dirs, bins, clear, U, standoff):
    """corridor_clearance() for many unit directions U (m x 2) in one numpy pass; same results.
    The breadcrumb shortcut search called the scalar version ~14 times per step (2026-12-19 Nano profile)."""
    U = np.asarray(U, dtype=np.float64).reshape(-1, 2)
    along = U.dot(dirs.T)                                     # (m, 72)
    unk = (bins == UNKNOWN_CM)
    blocked = np.any(unk[None, :] & (along > 0.85), axis=1)
    known = (~unk)[None, :] & (along > 0.01)
    perp = np.abs(dirs[None, :, 0] * U[:, 1:2] - dirs[None, :, 1] * U[:, 0:1]) * clear[None, :]
    in_tube = known & (perp < standoff)
    s_vals = clear[None, :] * along - np.sqrt(np.maximum(0.0, standoff * standoff - perp * perp))
    s_max = np.where(in_tube, s_vals, np.inf).min(axis=1)
    s_max = np.where(np.isfinite(s_max), s_max, 8.0)
    s_max = np.where(blocked, 0.0, s_max)
    return s_max, blocked


class HomeStore(object):
    """Persistent arming-time home-point store.

    Freezes home on arming/liftoff, survives brief EKF glitches, never
    overwrites mid-flight unless set_explicit() or reset() is called, and
    only unfreezes on the next arming after a landed disarm.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._rec = {
            'n': 0.0, 'e': 0.0, 'd': 0.0, 'yaw': 0.0,
            'h_ground': 0.196, 't_set': 0.0, 'valid': False, 'source': 'none',
        }
        self._frozen = False
        self._was_armed = False
        self._rearm_refresh = False
        self._last_ground = None

    @property
    def valid(self):
        return bool(self._rec['valid'])

    @property
    def frozen(self):
        return bool(self._frozen)

    def record(self):
        return dict(self._rec)

    def set_explicit(self, t, n, e, d, yaw, h_ground=0.196, source='explicit'):
        vals = [t, n, e, d, yaw, h_ground]
        if not np.isfinite(vals).all():
            return False
        self._rec = {
            'n': float(n), 'e': float(e), 'd': float(d),
            'yaw': float(wrap(yaw)),
            'h_ground': float(h_ground),
            't_set': float(t),
            'valid': True,
            'source': str(source),
        }
        self._frozen = True
        self._rearm_refresh = False
        return True

    def update(self, t, armed, landed, pos_ned, yaw, h, pos_valid=True, h_valid=True):
        try:
            t_f = float(t)
        except (TypeError, ValueError):
            t_f = 0.0
        pos_ok = False
        n = e = d = 0.0
        yaw_f = 0.0
        if pos_valid and pos_ned is not None and len(pos_ned) >= 2 and yaw is not None:
            try:
                n_v, e_v, y_v = float(pos_ned[0]), float(pos_ned[1]), float(yaw)
                if math.isfinite(n_v) and math.isfinite(e_v) and math.isfinite(y_v):
                    pos_ok = True
                    n, e, yaw_f = n_v, e_v, y_v
                    if len(pos_ned) >= 3 and pos_ned[2] is not None:
                        d_v = float(pos_ned[2])
                        if math.isfinite(d_v):
                            d = d_v
            except (TypeError, ValueError):
                pos_ok = False
        h_g = 0.196
        if h_valid and h is not None:
            try:
                h_v = float(h)
                if math.isfinite(h_v) and 0.05 < h_v < 1.2:
                    h_g = h_v
            except (TypeError, ValueError):
                pass

        if not armed:
            if self._was_armed and landed:
                self._rearm_refresh = True
            if pos_ok and landed:
                self._last_ground = {'t': t_f, 'n': n, 'e': e, 'd': d,
                                     'yaw': float(wrap(yaw_f)), 'h_ground': h_g}
            self._was_armed = False
            return self.record()

        # Armed: capture once on rising edge (or if not yet frozen).
        if not self._was_armed and self._rearm_refresh:
            self._frozen = False
            self._rearm_refresh = False

        if not self._frozen:
            if pos_ok:
                src = 'arming' if (not self._was_armed and landed) else (
                    'liftoff' if not landed else 'arming_delayed')
                self._rec = {
                    'n': n, 'e': e, 'd': d, 'yaw': float(wrap(yaw_f)),
                    'h_ground': h_g, 't_set': t_f, 'valid': True, 'source': src,
                }
                self._frozen = True
            elif (not landed and self._last_ground is not None
                  and 0.0 <= t_f - self._last_ground['t'] <= 2.5):
                g = self._last_ground
                self._rec = {
                    'n': g['n'], 'e': g['e'], 'd': g['d'], 'yaw': g['yaw'],
                    'h_ground': g['h_ground'], 't_set': t_f,
                    'valid': True, 'source': 'pre_arm_ground',
                }
                self._frozen = True

        self._was_armed = True
        return self.record()

    def vector_to_home(self, pos_ned):
        if not self._rec['valid'] or pos_ned is None or len(pos_ned) < 2:
            return None
        if not np.isfinite(pos_ned[:2]).all():
            return None
        return np.array([self._rec['n'] - float(pos_ned[0]),
                         self._rec['e'] - float(pos_ned[1])], dtype=np.float64)

    def save_shm(self, path='/dev/shm/drone_vio/.rth_home.json'):
        """Atomic tmpfs write; never call on an SD card path from callbacks."""
        d_dir = os.path.dirname(path)
        if d_dir:
            os.makedirs(d_dir, exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self._rec, f)
        os.replace(tmp, path)

    def load_shm(self, path='/dev/shm/drone_vio/.rth_home.json'):
        if not os.path.exists(path):
            return False
        try:
            with open(path) as f:
                rec = json.load(f)
            if not isinstance(rec, dict) or not rec.get('valid'):
                return False
            return self.set_explicit(
                rec.get('t_set', 0.0), rec['n'], rec['e'], rec.get('d', 0.0),
                rec.get('yaw', 0.0), rec.get('h_ground', 0.196),
                source=rec.get('source', 'shm'))
        except (OSError, ValueError, KeyError, TypeError):
            return False


class BreadcrumbTrail(object):
    """Records safe visited outbound NED (n, e) poses for cluttered RTH."""

    def __init__(self, spacing_m=0.45, min_clearance_m=0.45, swept_radius_m=0.40,
                 max_points=500, loop_prune_m=0.40):
        self.spacing_m = float(spacing_m)
        self.min_dist_cm = int(round((float(swept_radius_m) + float(min_clearance_m)) * 100.0))
        self.max_points = int(max_points)
        self.loop_prune_m = float(loop_prune_m)
        self._pts = []

    def reset(self, home_ne=None):
        self._pts = []
        if home_ne is not None and len(home_ne) >= 2 and np.isfinite(home_ne[:2]).all():
            self._pts.append((float(home_ne[0]), float(home_ne[1])))

    def record(self, pos_ne, h, bins=None, pos_valid=True, airborne=True):
        if (not airborne or not pos_valid or pos_ne is None or len(pos_ne) < 2
                or not np.isfinite(pos_ne[:2]).all() or not np.isfinite(h) or h < 0.45):
            return False
        if bins is not None:
            b = np.asarray(bins)
            if len(b) != NB:
                return False
            known = b != UNKNOWN_CM
            if int(np.sum(known)) < NB // 2:
                return False
            if int(np.min(b[known])) < self.min_dist_cm:
                return False
        pn, pe = float(pos_ne[0]), float(pos_ne[1])
        if self._pts:
            # Prune outbound loops so RTH does not re-fly circles.
            for idx in range(len(self._pts) - 2):
                dn = pn - self._pts[idx][0]
                de = pe - self._pts[idx][1]
                if dn * dn + de * de <= self.loop_prune_m * self.loop_prune_m:
                    self._pts = self._pts[:idx + 1]
                    return False
            ln, le = self._pts[-1]
            if math.hypot(pn - ln, pe - le) < self.spacing_m:
                return False
        self._pts.append((pn, pe))
        if len(self._pts) > self.max_points:
            # Keep index 0 (home) and drop oldest intermediate breadcrumb.
            self._pts.pop(1)
        return True

    def points(self):
        return list(self._pts)


class SeenGround(object):
    """Ground the D430 has seen clear, or the drone has flown over, during this flight (local NED, 0.20 m cells).

    The lidar sees walls and people all round, but only the forward depth camera sees low things. offboard_exec.py feeds this
    from take-off on, so RTH knows the way out. A cell counts from near_m on (closer, the tilted camera looks over low things)
    up to 0.30 m before the nearest return, and only for a flight height that is not lower than when it was seen.
    """

    RES = 0.20

    def __init__(self, near_m=1.35, far_m=3.2, half_deg=40.0, body_m=0.40, ttl_s=180.0, down_m=0.20, period_s=0.14):
        self.ttl_s, self.down_m, self.period_s = float(ttl_s), float(down_m), float(period_s)
        self.cells = {}                 # (ix, iy) -> (time, lowest height it was seen from)
        self.last_t = -1e9
        a = np.radians(np.arange(-half_deg, half_deg + 0.1, 2.5))
        deg = np.degrees(a) / 5.0
        self._a = a
        self._k0 = np.floor(deg + 1e-9).astype(int) % NB
        self._k1 = np.ceil(deg - 1e-9).astype(int) % NB
        self._r = np.arange(near_m, far_m + 0.01, 0.15)
        g = np.arange(-2, 3) * self.RES
        gx, gy = np.meshgrid(g, g)
        ok = np.hypot(gx, gy) <= body_m + 0.01
        self._bx, self._by = gx[ok], gy[ok]

    def reset(self):
        self.cells = {}
        self.last_t = -1e9

    def update(self, t, pos, yaw, h, bins):
        if t < self.last_t - 0.5:       # clock went back
            self.reset()
        if t - self.last_t < self.period_s or bins is None or len(bins) != NB:
            return
        if not np.isfinite([float(t), float(pos[0]), float(pos[1]), float(yaw), float(h)]).all():
            return
        self.last_t = float(t)
        b = np.asarray(bins, dtype=np.float64)
        d = np.where(b >= UNKNOWN_CM, 0.0, b * 0.01)
        lim = np.minimum(d[self._k0], d[self._k1]) - 0.30
        ok = self._r[:, None] <= lim[None, :]
        x = float(pos[0]) + np.concatenate([(self._r[:, None] * np.cos(self._a + yaw)[None, :])[ok], self._bx])
        y = float(pos[1]) + np.concatenate([(self._r[:, None] * np.sin(self._a + yaw)[None, :])[ok], self._by])
        now = (float(t), float(h))
        cut = t - self.ttl_s
        for c in set(zip(np.round(x / self.RES).astype(int).tolist(), np.round(y / self.RES).astype(int).tolist())):
            old = self.cells.get(c)
            self.cells[c] = now if old is None or old[0] < cut or old[1] >= h else (now[0], old[1])
        if len(self.cells) > 20000:
            self.cells = {c: v for c, v in self.cells.items() if v[0] >= cut}

    def clear_ahead(self, t, pos, u, look_m, h, half_m=0.30):
        """True if 2 * half_m (default: the drone's width) along unit vector u was seen clear for look_m from pos."""
        x, y, ux, uy = float(pos[0]), float(pos[1]), float(u[0]), float(u[1])
        cut = float(t) - self.ttl_s
        for d in np.arange(0.40, max(0.40, float(look_m)) + 0.01, 0.20).tolist():
            for s in (-half_m, 0.0, half_m):
                c = self.cells.get((int(round((x + ux * d - uy * s) / self.RES)), int(round((y + uy * d + ux * s) / self.RES))))
                if c is None or c[0] < cut or h < c[1] - self.down_m:
                    return False
        return True


def point_along(cur, wps, dist):
    """The point dist metres along the way cur -> wps[0] -> wps[1] ...; its end if the way is shorter."""
    p, left = np.asarray(cur, dtype=np.float64), float(dist)
    for w in wps:
        w = np.asarray(w, dtype=np.float64)
        d = vec_norm(w - p)
        if d >= left:
            return p + (w - p) * (left / max(d, 1e-9))
        left -= d
        p = w
    return p


class _ObstacleMap(object):
    """Sparse timestamped 2D occupancy map + fast stamped distance-field A*.

    Cells live in the continuous home-referenced EKF frame (res = 0.20 m).
    Cells observed inside the forward +-35 deg depth cone are tagged
    depth_seen=True so a side/rear 2D lidar ray passing OVER a low table can
    never erase that table while the drone detours around it.
    """

    def __init__(self, res=0.20, ttl=30.0, soft_r=1.65):
        self.res = float(res)
        self.ttl = float(ttl)
        self.cells = {}  # (ix, iy) -> [t_seen, depth_seen]
        self.last_t = -1e9
        rk = int(math.ceil(soft_r / self.res)) + 1
        self._rk = rk
        grid_idx = np.arange(-rk, rk + 1, dtype=np.float32) * float(self.res)
        gx, gy = np.meshgrid(grid_idx, grid_idx, indexing='ij')
        self._kern = np.hypot(gx, gy).astype(np.float32)

    def _cell(self, x, y):
        return int(round(x / self.res)), int(round(y / self.res))

    def update(self, t, pos, yaw, bins, clear):
        t = float(t)
        if t < self.last_t:
            # Backward clock jump (e.g. NTP/field_start.sh sync): reset timestamp baseline
            # and drop future-stamped cells so the obstacle map never freezes.
            self.cells = {k: v for k, v in self.cells.items() if v[0] <= t}
            self.last_t = t - 1.0
        if t - self.last_t < 0.08:
            return
        self.last_t = t
        res = self.res
        px, py = float(pos[0]), float(pos[1])
        rad_to_bin = 36.0 / math.pi
        bins, clear = np.asarray(bins).tolist(), np.asarray(clear).tolist()     # read one by one below: a list is much faster

        # 1. Exact angular-bin clearing + TTL expiry over existing cells.
        #    Checks each stored cell against the 5-deg bin that covers its azimuth,
        #    so cells between rays at 3-7 m range are cleanly erased when live
        #    sensors see past them (5x faster than ray-marching and eliminates
        #    drift smear / phantom speckles).
        if self.cells:
            cut = t - self.ttl
            cut_sh = t - min(self.ttl, 15.0)
            drop = []
            for key, info in self.cells.items():
                t_seen, depth_seen, is_shadow, hits = info[:4]
                if t_seen < (cut_sh if is_shadow else cut):
                    drop.append(key)
                    continue
                if t - t_seen <= 0.12:
                    continue
                dx = key[0] * res - px
                dy = key[1] * res - py
                dc = math.hypot(dx, dy)
                if dc < 0.15 or dc > 7.5:
                    continue
                ang_rel = wrap(math.atan2(dy, dx) - yaw)
                k = int(round((ang_rel % (2.0 * math.pi)) * rad_to_bin)) % NB
                if bins[k] == UNKNOWN_CM:
                    continue
                if dc < clear[k] - 0.25:
                    if _DEPTH_CONE_MASK[k] or not depth_seen:
                        drop.append(key)
            for key in drop:
                del self.cells[key]

        # 2. Insert new obstacle hits + 2.5D occlusion shadow behind near forward-depth hits.
        #    Cells beyond 2.0 m require 2 hits to filter 1-frame speckles; near hits
        #    (<= 2.0 m) become active immediately for safety.
        angles = yaw + _BIN_ANGLES
        ca = np.cos(angles).tolist()
        sa = np.sin(angles).tolist()
        for k in range(NB):
            if bins[k] == UNKNOWN_CM:
                continue
            d = clear[k]
            if not (0.15 < d < 7.85):
                continue
            cn, ce = ca[k], sa[k]
            in_depth = _DEPTH_CONE_MASK[k]
            hx = px + d * cn
            hy = py + d * ce
            c = (int(round(hx / res)),
                 int(round(hy / res)))
            prev = self.cells.get(c)
            depth_seen = in_depth or (prev[1] if prev is not None else False)
            prev_hits = prev[3] if (prev is not None and not prev[2]) else 0
            hits = max(2 if d <= 2.2 else 1, prev_hits + 1)
            self.cells[c] = [t, depth_seen, False, hits, hx, hy]
            if in_depth and 0.30 < d < 3.00 and hits >= 2:
                for extra in (0.20, 0.40, 0.60, 0.80, 1.00):
                    rs = d + extra
                    sx = px + rs * cn
                    sy = py + rs * ce
                    cs = (int(round(sx / res)),
                          int(round(sy / res)))
                    ps = self.cells.get(cs)
                    if ps is None or ps[2]:
                        self.cells[cs] = [t, True, True, 2, sx, sy]

    def merge_depth_memory(self, t, pos, yaw, bins, clear, max_age=15.0):
        """Merge recently observed forward-depth cells (e.g. low tables below
        lidar plane) into side/rear bins so neither direct_clear nor landing-spot
        verification forgets a low obstacle while the drone turns away.
        Never projects synthetic is_shadow cells, never preserves future-stamped
        cells across backward clock jumps, and never overwrites UNKNOWN_CM (65535)."""
        if not self.cells:
            return bins, clear
        tf = float(t)
        if self.last_t > -1e8 and tf < self.last_t - 0.5:
            # Backward clock jump during acquire/descend (when update() does not run):
            # purge future-stamped cells immediately so stale obstacles never freeze.
            self.cells.clear()
            self.last_t = tf
            return bins, clear
        px, py = float(pos[0]), float(pos[1])
        res = self.res
        out_bins = bins.copy()
        out_clear = clear.copy()
        rad_to_bin = 36.0 / math.pi
        cut = tf - float(max_age)
        for (ix, iy), info in self.cells.items():
            # Skip non-depth cells, synthetic occlusion shadows (info[2]),
            # low-confidence single hits, expired cells, and future-stamped cells.
            if not info[1] or info[2] or info[3] < 2 or info[0] < cut or info[0] > tf + 0.5:
                continue
            cx = info[4] if len(info) >= 6 else (ix * res)
            cy = info[5] if len(info) >= 6 else (iy * res)
            dx = cx - px
            dy = cy - py
            d2 = dx * dx + dy * dy
            if d2 > 16.0 or d2 < 0.04:  # within 0.2..4.0 m
                continue
            ang_rel = wrap(math.atan2(dy, dx) - yaw)
            # Inside forward depth cone, live depth is authoritative.
            if abs(ang_rel) <= math.radians(42.0):
                continue
            k = int(round((ang_rel % (2.0 * math.pi)) * rad_to_bin)) % NB
            d = math.sqrt(d2)
            cm = int(round(d * 100.0))
            if out_bins[k] != UNKNOWN_CM and d < out_clear[k]:
                out_bins[k] = cm
                out_clear[k] = d
        return out_bins, out_clear

    def drop_shadows_near(self, p, r):
        """Remove 2.5D occlusion-shadow cells (a guess that an obstacle extends up to 1 m behind its seen face)
        within r of p. Used around home: a shadow behind a box 1.1-1.3 m from home covered home and A* gave up
        ("no clear detour", 2026-12-19). Real returns stay; the 20 Hz shield and the landing clear-spot check
        still use the live bins."""
        x0, y0, r2, res = float(p[0]), float(p[1]), float(r) * float(r), self.res
        drop = [c for c, info in self.cells.items()
                if info[2] and (c[0] * res - x0) ** 2 + (c[1] * res - y0) ** 2 < r2]
        for c in drop:
            del self.cells[c]
        return len(drop)

    def drop_near(self, p, r):
        """Forget every cell within r of p (home, while it is too far away to judge: home_blocked_judge_m)."""
        x0, y0, r2, res = float(p[0]), float(p[1]), float(r) * float(r), self.res
        far = 1.01 * float(r)       # most cells are further off in x alone: that costs no squares
        drop = []
        for c, v in self.cells.items():
            dx = (v[4] if len(v) >= 6 else c[0] * res) - x0
            if -far < dx < far and dx ** 2 + ((v[5] if len(v) >= 6 else c[1] * res) - y0) ** 2 < r2:
                drop.append(c)
        for c in drop:
            del self.cells[c]

    def carve_dynamic_trail(self, trail_pts, extra_r=0.28):
        """Remove pre-confirmation ghost cells left along confirmed moving bystanders' paths."""
        if not trail_pts or not self.cells:
            return 0
        res = self.res
        drop = []
        circles = [(float(px), float(py), (max(0.24, float(pr)) + float(extra_r)) ** 2)
                   for (px, py, pr) in trail_pts]
        for c in self.cells:
            cx = c[0] * res
            cy = c[1] * res
            for px, py, r2 in circles:
                dx = cx - px
                dy = cy - py
                if dx * dx + dy * dy <= r2:
                    drop.append(c)
                    break
        for c in drop:
            del self.cells[c]
        return len(drop)

    def _hit_centres(self, real_only=False):
        """Confirmed (>= 2 hits) cells as points: cell centres as A* sees them (incl. occlusion shadows), or with
        real_only the measured positions of real returns (no shadows, no 0.2 m rounding: a wall 1.10 m from
        home has centres at 1.00 m)."""
        if real_only:
            pts = [(info[4], info[5]) for info in self.cells.values() if info[3] >= 2 and not info[2]]
            return np.asarray(pts, dtype=np.float64) if pts else None
        pts = [(ix, iy) for (ix, iy), info in self.cells.items() if info[3] >= 2]
        if not pts:
            return None
        return np.asarray(pts, dtype=np.float64) * self.res

    def clearance_at(self, p, pts=None):
        """Distance from p to the nearest confirmed (>= 2 hits) map cell centre, m (inf when none)."""
        pts = self._hit_centres() if pts is None else pts
        if pts is None:
            return float('inf')
        return float(np.min(np.hypot(pts[:, 0] - float(p[0]), pts[:, 1] - float(p[1]))))

    def nearest_free_point(self, goal, cur, need, r_max=2.6, step=0.1, n_ang=36):
        """Closest point to goal (rings of step m, up to r_max) that is >= need from every confirmed cell;
        among equally close points the one nearest cur. None when there is none."""
        pts = self._hit_centres()
        goal = np.asarray(goal, dtype=np.float64)
        if pts is None:
            return goal.copy()
        ang = np.arange(n_ang) * (2.0 * math.pi / n_ang)
        ring = np.column_stack((np.cos(ang), np.sin(ang)))
        for r in np.arange(step, r_max + 1e-6, step):
            cand = goal + r * ring
            d = np.min(np.hypot(cand[:, None, 0] - pts[None, :, 0], cand[:, None, 1] - pts[None, :, 1]), axis=1)
            ok = np.flatnonzero(d >= need)
            if ok.size:
                c = cand[ok]
                return c[int(np.argmin(np.hypot(c[:, 0] - cur[0], c[:, 1] - cur[1])))].copy()
        return None

    def nearest_reachable_free_point(self, goal, cur, need, nav_r, r_max=2.6, step=0.1, n_ang=36):
        """Closest free point to goal that is TOPOLOGICALLY REACHABLE from cur on the distance field.

        Fixes Handover #8: when a box ~1.0 m from home sits in a narrow room whose side walls seal the
        far side of the box, nearest_free_point() picked a wait spot behind the box that A* could never
        reach, causing a 52 s wandering timeout 2.85 m out. BFS over cells with dist >= nav_r restricts
        candidates to the drone's connected free-space component, so RTH flies directly to the closest
        reachable wait spot (far side when open, drone's side when sealed) and holds cleanly.
        """
        pts = self._hit_centres()
        goal = np.asarray(goal, dtype=np.float64)
        cur = np.asarray(cur, dtype=np.float64)
        if pts is None:
            return goal.copy()
        nav_r = float(nav_r)
        need = float(need)
        dist, ox, oy = self._build_field(cur, goal, max(need, nav_r) + 0.5, pad=4.0)
        rows, cols = dist.shape
        sr = max(0, min(rows - 1, int(round(cur[0] / self.res)) - ox))
        sc = max(0, min(cols - 1, int(round(cur[1] / self.res)) - oy))
        dist_list = dist.ravel().tolist()
        start_idx = sr * cols + sc
        reachable = set([start_idx])
        q = collections.deque([start_idx])
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        while q:
            idx = q.popleft()
            r0 = idx // cols
            c0 = idx - r0 * cols
            d0 = dist_list[idx]
            for dr, dc in nbrs:
                nr = r0 + dr
                nc = c0 + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    nidx = nr * cols + nc
                    if nidx in reachable:
                        continue
                    dn = dist_list[nidx]
                    if dn >= nav_r or (d0 < nav_r and dn > d0 + 0.015 and dn >= 0.45):
                        reachable.add(nidx)
                        q.append(nidx)

        def _is_reach(pt):
            rr = int(round(float(pt[0]) / self.res)) - ox
            cc = int(round(float(pt[1]) / self.res)) - oy
            if 0 <= rr < rows and 0 <= cc < cols and (rr * cols + cc) in reachable:
                return True
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = rr + dr, cc + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    nidx = nr * cols + nc
                    if nidx in reachable and dist_list[nidx] >= nav_r:
                        return True
            return False

        ang = np.arange(n_ang) * (2.0 * math.pi / n_ang)
        ring = np.column_stack((np.cos(ang), np.sin(ang)))
        # Pass 1: exact need within r_max, then expanded r_max + 0.8 m (handles wide boxes near home).
        for lim_r, req_d in ((r_max, need), (r_max + 0.8, need), (r_max, max(nav_r + 0.04, 1.08))):
            for r in np.arange(step, lim_r + 1e-6, step):
                cand = goal + r * ring
                d = np.min(np.hypot(cand[:, None, 0] - pts[None, :, 0], cand[:, None, 1] - pts[None, :, 1]), axis=1)
                ok = np.flatnonzero(d >= req_d)
                if not ok.size:
                    continue
                reach_c = [cand[i] for i in ok if _is_reach(cand[i])]
                if reach_c:
                    arr = np.asarray(reach_c, dtype=np.float64)
                    return arr[int(np.argmin(np.hypot(arr[:, 0] - cur[0], arr[:, 1] - cur[1])))].copy()
        return None

    def segment_clear(self, p0, p1, standoff, max_dist=3.5):
        """Check whether any mapped cell lies within standoff of segment p0 -> p1."""
        if not self.cells:
            return True
        x0, y0 = float(p0[0]), float(p0[1])
        vx = float(p1[0]) - x0
        vy = float(p1[1]) - y0
        seg_len = math.hypot(vx, vy)
        if seg_len < 1e-6:
            return True
        use_len = min(seg_len, float(max_dist))
        ux, uy = vx / seg_len, vy / seg_len
        r2_lim = float(standoff) * float(standoff)
        res = self.res
        for (ix, iy), info in self.cells.items():
            if info[3] < 2:
                continue
            dx = ix * res - x0
            dy = iy * res - y0
            proj = dx * ux + dy * uy
            if proj < -0.25 or proj > use_len + 0.25:
                continue
            clamped = max(0.0, min(use_len, proj))
            ex = dx - clamped * ux
            ey = dy - clamped * uy
            if ex * ex + ey * ey < r2_lim:
                return False
        return True

    def _build_field(self, start, goal, soft_r, pad=4.0, max_cells=76):
        res = self.res
        min_x = min(start[0], goal[0]) - pad
        max_x = max(start[0], goal[0]) + pad
        min_y = min(start[1], goal[1]) - pad
        max_y = max(start[1], goal[1]) + pad
        ox = int(math.floor(min_x / res))
        oy = int(math.floor(min_y / res))
        rows = int(math.ceil(max_x / res)) - ox + 1
        cols = int(math.ceil(max_y / res)) - oy + 1
        if rows > max_cells:
            cx = int(round(0.5 * (start[0] + goal[0]) / res))
            ox = cx - max_cells // 2
            rows = max_cells
        if cols > max_cells:
            cy = int(round(0.5 * (start[1] + goal[1]) / res))
            oy = cy - max_cells // 2
            cols = max_cells

        dist = np.full((rows, cols), float(soft_r) + 1.0, dtype=np.float32)
        rk = self._rk
        kern = self._kern
        for (ix, iy), info in self.cells.items():
            if info[3] < 2:
                continue
            r = ix - ox
            c = iy - oy
            if r + rk < 0 or r - rk >= rows or c + rk < 0 or c - rk >= cols:
                continue
            r0 = max(0, r - rk)
            r1 = min(rows, r + rk + 1)
            c0 = max(0, c - rk)
            c1 = min(cols, c + rk + 1)
            kr0 = r0 - (r - rk)
            kc0 = c0 - (c - rk)
            sub = dist[r0:r1, c0:c1]
            np.minimum(sub, kern[kr0:kr0 + (r1 - r0), kc0:kc0 + (c1 - c0)], out=sub)
        return dist, ox, oy

    def _los_clear(self, dist, ox, oy, p0, p1, hard_r):
        seg = p1 - p0
        length = vec_norm(seg)
        if length < 1e-6:
            return True
        n_steps = max(2, int(math.ceil(length / (0.65 * self.res))))
        rows, cols = dist.shape
        for i in range(1, n_steps + 1):
            frac = float(i) / n_steps
            x = p0[0] + frac * seg[0]
            y = p0[1] + frac * seg[1]
            r = int(round(x / self.res)) - ox
            c = int(round(y / self.res)) - oy
            if r < 0 or r >= rows or c < 0 or c >= cols:
                return False
            if float(dist[r, c]) < hard_r:
                return False
        return True

    def plan(self, start, goal, hard_r, soft_r, soft_weight=4.0,
             max_expansions=3500, horizon_m=10.0, pad=4.0, max_cells=76):
        """Plan an obstacle-free 2D path from start to goal (or horizon subgoal).

        Returns (waypoints_list_of_ndarray, status) where status is
        'ok' or 'dead_end'.
        """
        start = np.asarray(start, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        vec = goal - start
        total_d = vec_norm(vec)
        if total_d < 0.15:
            return [goal], 'ok'
        if total_d > horizon_m:
            plan_goal = start + (horizon_m / total_d) * vec
        else:
            plan_goal = goal

        dist, ox, oy = self._build_field(start, plan_goal, soft_r, pad, max_cells)
        rows, cols = dist.shape
        sr = max(0, min(rows - 1, int(round(start[0] / self.res)) - ox))
        sc = max(0, min(cols - 1, int(round(start[1] / self.res)) - oy))
        gr = max(0, min(rows - 1, int(round(plan_goal[0] / self.res)) - ox))
        gc = max(0, min(cols - 1, int(round(plan_goal[1] / self.res)) - oy))

        # If EKF drift temporarily places distant goal slightly inside wall inflation,
        # project planning target to nearest clear cell within 1.5 m so the drone
        # approaches close enough for lidar-map / pad lock to correct drift.
        goal_shifted = False
        if float(dist[gr, gc]) < hard_r and total_d > 1.8:
            rad = int(round(1.5 / self.res))
            best_g = None
            best_d2 = 1e18
            for rr in range(max(0, gr - rad), min(rows, gr + rad + 1)):
                for cc in range(max(0, gc - rad), min(cols, gc + rad + 1)):
                    if float(dist[rr, cc]) >= hard_r:
                        d2 = (rr - gr) * (rr - gr) + (cc - gc) * (cc - gc)
                        if d2 <= rad * rad and d2 < best_d2:
                            best_d2 = d2
                            best_g = (rr, cc)
            if best_g is not None:
                gr, gc = best_g
                goal_shifted = True

        # Flat int indexing + Python list lookup is ~4-5x faster than numpy scalar
        # indexing inside the A* loop (important for Jetson Nano CPU budget).
        dist_list = dist.ravel().tolist()
        nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))

        inv_span = 1.0 / max(soft_r - hard_r, 0.05)
        start_idx = sr * cols + sc
        goal_idx = gr * cols + gc
        dr0 = abs(sr - gr)
        dc0 = abs(sc - gc)
        h0 = (dr0 if dr0 > dc0 else dc0) + 0.4142 * (dc0 if dr0 > dc0 else dr0)
        g_score = {start_idx: 0.0}
        came = {}
        pq = [(h0, 0.0, start_idx)]
        closed = set()
        found = None
        best_node = start_idx
        best_h = h0
        expansions = 0
        heappop = heapq.heappop
        heappush = heapq.heappush
        hard_near = hard_r - 0.12

        while pq and expansions < max_expansions:
            _, g_cur, idx = heappop(pq)
            if idx in closed:
                continue
            closed.add(idx)
            expansions += 1
            r = idx // cols
            c = idx - r * cols
            dr = r - gr
            if dr < 0:
                dr = -dr
            dc = c - gc
            if dc < 0:
                dc = -dc
            hc = (dr if dr > dc else dc) + 0.4142 * (dc if dr > dc else dr)
            if hc < best_h:
                best_h = hc
                best_node = idx
            d_cur = dist_list[idx]
            if idx == goal_idx or (dr <= 1 and dc <= 1 and d_cur >= hard_r):
                found = idx
                break
            for d_r, d_c, step in nbrs:
                nr = r + d_r
                nc = c + d_c
                if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                    continue
                nidx = nr * cols + nc
                if nidx in closed:
                    continue
                d_nxt = dist_list[nidx]
                if d_nxt < hard_r:
                    if d_cur < hard_r and d_nxt > d_cur + 0.015:
                        mult = 12.0
                    elif abs(nr - gr) <= 1 and abs(nc - gc) <= 1 and d_nxt >= hard_near:
                        mult = 8.0
                    else:
                        continue
                elif d_nxt < soft_r:
                    frac = (soft_r - d_nxt) * inv_span
                    mult = 1.0 + soft_weight * frac * frac
                else:
                    mult = 1.0
                ng = g_cur + step * mult
                if ng < g_score.get(nidx, 1e18):
                    g_score[nidx] = ng
                    came[nidx] = idx
                    ndr = nr - gr
                    if ndr < 0:
                        ndr = -ndr
                    ndc = nc - gc
                    if ndc < 0:
                        ndc = -ndc
                    nh = (ndr if ndr > ndc else ndc) + 0.4142 * (ndc if ndr > ndc else ndr)
                    heappush(pq, (ng + nh, ng, nidx))

        if found is None:
            if total_d > horizon_m and best_h < h0 - 3.0 and dist_list[best_node] >= hard_r:
                found = best_node
            else:
                return [], 'dead_end'

        # Reconstruct path in world coords.
        raw_pts = []
        cur_k = found
        while cur_k in came:
            rr = cur_k // cols
            cc = cur_k - rr * cols
            raw_pts.append(np.array([(rr + ox) * self.res,
                                     (cc + oy) * self.res], dtype=np.float64))
            cur_k = came[cur_k]
        raw_pts.reverse()
        if not raw_pts:
            return [plan_goal], 'ok'
        if total_d <= horizon_m and found == goal_idx and not goal_shifted:
            raw_pts[-1] = goal

        # String-pull smoothing on the distance field so detour legs are clean and straight.
        smooth = []
        anchor = start
        idx = 0
        n_pts = len(raw_pts)
        while idx < n_pts:
            far = idx
            for j in range(n_pts - 1, idx, -1):
                if self._los_clear(dist, ox, oy, anchor, raw_pts[j], hard_r):
                    far = j
                    break
            smooth.append(raw_pts[far])
            anchor = raw_pts[far]
            idx = far + 1
        smooth = self._ego_nudge_waypoints(start, smooth, dist, ox, oy, hard_r, soft_r)
        return smooth, 'ok'

    def _ego_nudge_waypoints(self, start, waypoints, dist, ox, oy, hard_r, soft_r,
                             iters=2, max_nudge=0.35):
        """EGO-Planner-inspired (Zhou et al. RA-L 2021) ESDF-free repulsive gradient smoothing.

        Pushes interior string-pulled detour waypoints along the local distance-field gradient away
        from obstacle corners toward corridor medial axes (< 0.05 ms; strictly preserves LOS and
        monotonic clearance improvement).
        """
        if len(waypoints) < 2 or iters <= 0 or max_nudge <= 0.0:
            return waypoints
        rows, cols = dist.shape
        res = self.res
        out = [p.copy() for p in waypoints]
        for _ in range(int(iters)):
            changed = False
            for i in range(len(out) - 1):
                p = out[i]
                r = int(round(float(p[0]) / res)) - ox
                c = int(round(float(p[1]) / res)) - oy
                if r <= 0 or r >= rows - 1 or c <= 0 or c >= cols - 1:
                    continue
                d_cur = float(dist[r, c])
                if d_cur >= soft_r:
                    continue
                gx = 0.5 * (float(dist[r + 1, c]) - float(dist[r - 1, c])) / res
                gy = 0.5 * (float(dist[r, c + 1]) - float(dist[r, c - 1])) / res
                gn = math.hypot(gx, gy)
                if gn < 1e-4:
                    continue
                step_m = min(float(max_nudge), max(0.08, 0.45 * (soft_r - d_cur)))
                cand = np.array([float(p[0]) + step_m * (gx / gn),
                                 float(p[1]) + step_m * (gy / gn)], dtype=np.float64)
                rn = int(round(float(cand[0]) / res)) - ox
                cn = int(round(float(cand[1]) / res)) - oy
                if rn < 0 or rn >= rows or cn < 0 or cn >= cols:
                    continue
                if float(dist[rn, cn]) <= d_cur + 0.01:
                    continue
                prev_p = start if i == 0 else out[i - 1]
                next_p = out[i + 1]
                if (self._los_clear(dist, ox, oy, prev_p, cand, hard_r)
                        and self._los_clear(dist, ox, oy, cand, next_p, hard_r)):
                    out[i] = cand
                    changed = True
            if not changed:
                break
        return out


def _effective_corridor_standoff(dirs, bins, clear, standoff, min_standoff):
    """Compute opposing-wall midpoint standoff for narrow corridors (2.10-2.38 m).

    In open space or near a single wall/pillar, returns nominal `standoff` (1.20 m) unchanged.
    When two nearly-opposing walls (dot < -0.5) sit closer than 2 * standoff with both still
    at least min_standoff - 0.04 m away (e.g. 2.20 m or 2.34 m corridors), yields smoothly
    to their midpoint margin so leg_blocked and direct_clear do not 20 Hz replan-storm.
    """
    known = (bins != UNKNOWN_CM)
    if not np.any(known):
        return standoff, False
    enc = np.flatnonzero(known & (clear < standoff))
    if enc.size == 0:
        return standoff, False
    # Only consider opposing-wall corridor pairs whose individual walls are safe (>= floor_r).
    floor_r = max(0.55, float(min_standoff) - 0.04)
    cand_b = np.flatnonzero(known & (clear < standoff + 0.30) & (clear >= floor_r))
    if cand_b.size == 0:
        return standoff, False
    best_mid = standoff
    narrow = False
    two_st = 2.0 * float(standoff)
    for ia in enc:
        ra = float(clear[ia])
        if ra < floor_r:
            continue
        dots = dirs[cand_b].dot(dirs[ia])
        opp = cand_b[(dots < -0.5) & ((ra + clear[cand_b]) < two_st)]
        if opp.size:
            mid = 0.5 * (ra + float(np.min(clear[opp])))
            eff = max(floor_r, min(float(standoff), mid - 0.04))
            if eff < best_mid:
                best_mid = eff
                narrow = True
    return best_mid, narrow


def _side_relief(dirs, bins, clear, u, standoff, floor_r):
    """Ranges for the shield while flying past something closer than the standoff: (bins, clear).

    With 1.02 m to a wall and 1.20 m wanted, the wall points diagonally ahead are inside 1.20 m too, and the shield let RTH creep
    at 0.02-0.2 m/s for 15 s behind a 2.24 m gap (PX4 SITL 2026-12-23). What lies more than 45 deg off the way may come as close as
    it is now, but never closer than floor_r. What lies ahead keeps the full standoff."""
    known = bins != UNKNOWN_CM
    side = known & (dirs.dot(np.asarray(u, dtype=np.float64)) < 0.70)
    if not np.any(side):
        return bins, clear
    near = float(np.min(clear[side]))
    if near >= standoff + 0.08 or near < floor_r:
        return bins, clear
    add = float(standoff) - max(float(floor_r), min(float(standoff), near - 0.08))
    if add <= 0.0:
        return bins, clear
    c2, b2 = clear.copy(), bins.copy()
    c2[side] += add
    b2[side] = np.minimum(b2[side] + int(round(100.0 * add)), UNKNOWN_CM - 1)
    return b2, c2


def _way_m(cur, wps):
    p = np.vstack([np.asarray(cur, dtype=np.float64)[None, :2]] + [np.asarray(w, dtype=np.float64)[None, :2] for w in wps])
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T)))


def _near_part_clear(omap, cur, wps, near_m, need):
    """True if the first near_m metres of the way keep `need` metres to what was really seen."""
    pts = omap._hit_centres(real_only=True)
    if pts is None:
        return True
    a, left = np.asarray(cur, dtype=np.float64)[:2], float(near_m)
    # where the drone already is may be closer than that: then the way must not get any closer
    need = min(float(need), omap.clearance_at(a, pts) - 0.02)
    for w in wps:
        w = np.asarray(w, dtype=np.float64)[:2]
        d = float(np.hypot(*(w - a)))
        for s in np.arange(0.1, min(d, left) + 1e-6, 0.1):
            if omap.clearance_at(a + (w - a) * (s / d), pts) < need:
                return False
        left -= d
        if left <= 0.0:
            break
        a = w
    return True


def _in_sight_beside(omap, cur, tgt, need, near_m, r_max, near_need=0.92):
    """The point in direct view from cur that is nearest to tgt (at most r_max from it), or None. The straight way there keeps
    `need` metres to what was really seen, near_need on its first near_m metres.

    A heading error of 5 deg turns the breadcrumb line across the corridor and into its wall; A* then looks for a way round
    to the wrong side of that wall, through places never seen. The corridor in view is the better guide."""
    pts = omap._hit_centres(real_only=True)
    cur, tgt = np.asarray(cur, dtype=np.float64)[:2], np.asarray(tgt, dtype=np.float64)[:2]
    v = tgt - cur
    d = float(np.hypot(*v))
    if pts is None or len(pts) == 0 or d < 1.0:
        return None
    ang = math.atan2(v[1], v[0]) + np.radians(np.arange(-30.0, 30.1, 3.0))
    s = np.arange(0.2, d + 0.3, 0.2)
    ray = cur + s[None, :, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1)[:, None, :]
    q = pts[np.hypot(pts[:, 0] - cur[0], pts[:, 1] - cur[1]) < d + 2.0]
    if len(q) == 0:
        return None
    clr = np.sqrt(((ray[:, :, None, :] - q[None, None]) ** 2).sum(-1).min(-1))
    lim = np.where(s <= near_m, min(near_need, omap.clearance_at(cur, pts) - 0.02), need)
    free = np.cumprod(clr >= lim, axis=1).astype(bool) & (s >= 1.0)
    off = np.where(free, np.hypot(ray[:, :, 0] - tgt[0], ray[:, :, 1] - tgt[1]), np.inf)
    i = np.unravel_index(int(np.argmin(off)), off.shape)
    return ray[i].copy() if off[i] <= r_max else None


def _swap_plan(cur, old, new, tgt):
    """Take the new plan while the leg of the old one is still clear? Yes when it starts the same way, or is a third shorter
    to the target. Not otherwise, so that the drone does not swing between the two sides of a box.

    Without the second case one bad plan stuck: RTH turned its back on the way home for 25 s while every new plan was right
    (SITL 2026-12-23)."""
    a, b = np.asarray(old[0], dtype=np.float64)[:2] - cur, np.asarray(new[0], dtype=np.float64)[:2] - cur
    na, nb = vec_norm(a), vec_norm(b)
    if na < 0.10 or nb < 0.10 or float(np.dot(a, b)) / (na * nb) > 0.5:
        return True
    lo, ln = [_way_m(cur, w) + vec_norm(np.asarray(w[-1], dtype=np.float64)[:2] - tgt) for w in (old, new)]
    return ln < 0.67 * lo


def plan_with_fallbacks(omap, cur, plan_tgt, goal_pos, has_crumb, cfg):
    """_plan_near(), and only if that finds no way the same search over a wider area."""
    near = wps, status = _plan_near(omap, cur, plan_tgt, goal_pos, has_crumb, cfg)
    short = status == 'ok' and _ends_short(cur, wps, plan_tgt, cfg['plan_horizon_m'])
    if (status != 'ok' or short) and cfg.get('wide_pad_m'):
        for hard_r in (cfg['standoff_m'] + cfg['plan_margin_m'], cfg['min_standoff_m']):
            wps, status = omap.plan(cur, plan_tgt, hard_r, cfg['soft_standoff_m'], soft_weight=cfg['soft_weight'],
                                    max_expansions=cfg['wide_max_expansions'], horizon_m=cfg['plan_horizon_m'],
                                    pad=cfg['wide_pad_m'], max_cells=cfg['wide_max_cells'])
            if status == 'ok' and wps and not _ends_short(cur, wps, plan_tgt, cfg['plan_horizon_m']):
                a, b = [np.asarray(q, dtype=np.float64)[:2] for q in (cur, plan_tgt)]
                rest = vec_norm(np.asarray(wps[-1], dtype=np.float64)[:2] - b)
                if _way_m(cur, wps) + rest <= vec_norm(a - b) + cfg['wide_max_extra_m']:
                    break
            wps, status = [], 'dead_end'
    return near if short and status != 'ok' else (wps, status)


def _ends_short(cur, wps, tgt, horizon_m):
    """With the target beyond horizon_m plan() also calls it a way when it only got 0.6 m nearer. In front of a wide wall such a stub took
    turns with the way round: RTH swung to and fro for 30 s and gave up (home 14-20 m away, 2026-12-24)."""
    a, b = [np.asarray(q, dtype=np.float64)[:2] for q in (cur, tgt)]
    d = float(np.linalg.norm(b - a))
    if d <= horizon_m or not wps:
        return False
    return float(np.linalg.norm(np.asarray(wps[-1], dtype=np.float64)[:2] - a - (b - a) * (horizon_m / d))) > 1.8


def _beyond(wps, corners, pad):
    """The way leaves the area of the normal search: pad metres round the corners."""
    c = np.array([np.asarray(q, dtype=np.float64)[:2] for q in corners])
    w = np.array([np.asarray(q, dtype=np.float64)[:2] for q in wps])
    return bool(np.any(w < c.min(axis=0) - pad - 0.2) or np.any(w > c.max(axis=0) + pad + 0.2))


def _plan_near(omap, cur, plan_tgt, goal_pos, has_crumb, cfg):
    """_plan_ladder(), and along the breadcrumbs also the squeeze margins when that finds nothing or a long way round."""
    wps, status = _plan_ladder(omap, cur, plan_tgt, goal_pos, has_crumb, cfg)
    if not has_crumb or not cfg.get('squeeze_margins_m'):
        return wps, status
    way = _way_m(cur, wps) if status == 'ok' and wps else float('inf')
    straight = float(np.hypot(*(np.asarray(plan_tgt, dtype=np.float64)[:2] - np.asarray(cur, dtype=np.float64)[:2])))
    if way <= 1.5 * straight + 1.5:
        return wps, status
    side = max(1.2, float(cfg.get('crumb_side_m', 0.0)) + 0.5, 0.4 * straight)
    for m in (0.92,) + tuple(cfg['squeeze_margins_m']):
        q = _in_sight_beside(omap, cur, plan_tgt, m, cfg['squeeze_near_m'], side)
        if q is not None:
            return [q], 'ok'
        if m == 0.92:
            continue                                      # A* tried that
        kw = dict(soft_weight=cfg['soft_weight'] * 2.5, max_expansions=cfg['max_expansions'], horizon_m=cfg['plan_horizon_m'])
        w2, s2 = omap.plan(cur, plan_tgt, m, cfg['soft_standoff_m'], **kw)
        if s2 != 'ok':     # the breadcrumb itself is too close to a mark: beside it
            q = omap.nearest_reachable_free_point(plan_tgt, cur, m, m, max(1.2, float(cfg.get('crumb_side_m', 0.0)) + 0.5))
            if q is not None and float(np.hypot(*(q - np.asarray(cur, dtype=np.float64)[:2]))) > 0.25:
                w2, s2 = omap.plan(cur, q, m, cfg['soft_standoff_m'], **kw)
        if (s2 == 'ok' and w2 and _way_m(cur, w2) < min(0.7 * way, 1.5 * straight + 1.5)
                and _near_part_clear(omap, cur, w2, cfg['squeeze_near_m'], 0.92)):
            return w2, s2
    return wps, status


def _plan_ladder(omap, cur, plan_tgt, goal_pos, has_crumb, cfg):
    """The A* attempt ladder (planning margin -> standoff -> min standoff -> narrow corridor -> straight home)."""
    standoff = cfg['standoff_m']
    plan_r = standoff + cfg['plan_margin_m']
    kw = dict(max_expansions=cfg['max_expansions'], horizon_m=cfg['plan_horizon_m'])
    wps, status = omap.plan(cur, plan_tgt, plan_r, cfg['soft_standoff_m'], soft_weight=cfg['soft_weight'], **kw)
    if status != 'ok':
        wps, status = omap.plan(cur, plan_tgt, standoff, cfg['soft_standoff_m'],
                                soft_weight=cfg['soft_weight'] * 1.5, **kw)
    if status != 'ok' and cfg['min_standoff_m'] < standoff:
        wps, status = omap.plan(cur, plan_tgt, cfg['min_standoff_m'], cfg['soft_standoff_m'],
                                soft_weight=cfg['soft_weight'] * 2.0, **kw)
    if status != 'ok' and cfg['min_standoff_m'] > 0.96:
        # Handle 0.20 m grid rounding in 2.10-2.38 m corridors (e.g. +-1.10 m walls snap to +-1.00 m).
        # Verify real unrounded clearance at cur is at least min_standoff_m - 0.04 m (0.98-1.00 m).
        real_pts = omap._hit_centres(real_only=True)
        real_clr = omap.clearance_at(cur, real_pts)
        if real_clr >= cfg['min_standoff_m'] - 0.06:
            wps, status = omap.plan(cur, plan_tgt, max(0.92, cfg['min_standoff_m'] - 0.08),
                                    cfg['soft_standoff_m'], soft_weight=cfg['soft_weight'] * 2.5, **kw)
    if status != 'ok' and has_crumb:
        # Drift moved the breadcrumb line sideways, so this crumb is too close to a wall: aim beside it (2026-12-23).
        q = omap.nearest_reachable_free_point(plan_tgt, cur, cfg['min_standoff_m'], cfg['min_standoff_m'],
                                              max(1.2, float(cfg.get('crumb_side_m', 0.0)) + 0.5))
        if q is not None and vec_norm(q - cur) > 0.25:
            wps, status = omap.plan(cur, q, max(0.92, cfg['min_standoff_m'] - 0.08), cfg['soft_standoff_m'],
                                    soft_weight=cfg['soft_weight'] * 2.5, **kw)
    if status != 'ok' and has_crumb:
        # If breadcrumb target itself is blocked, try planning directly to home.
        wps, status = omap.plan(cur, goal_pos, plan_r, cfg['soft_standoff_m'], soft_weight=cfg['soft_weight'], **kw)
    return wps, status


def _snapshot_map(omap):
    """Planner-only copy of an _ObstacleMap: update() replaces cell lists, never mutates them, so a
    shallow dict copy is a consistent snapshot."""
    m = _ObstacleMap.__new__(_ObstacleMap)
    m.res = omap.res
    m.ttl = omap.ttl
    m.cells = dict(omap.cells)
    m.last_t = omap.last_t
    m._rk = omap._rk
    m._kern = omap._kern
    return m


class _PlanWorker(object):
    """One daemon thread running A* detour planning and nearest_reachable_free_point() off the 20 Hz loop.

    Latest request wins per owner per channel ('detour' and 'wait_spot' never clobber each other).
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._req = None
        self._req_wait = None
        self._res = {}
        self._res_wait = {}
        self.busy_owner = None
        self.busy_wait_owner = None
        self.last_ms = None
        self.last_wait_ms = None
        self._thr = threading.Thread(target=self._run, name='rth_plan', daemon=True)
        self._thr.start()

    def submit(self, owner, seq, omap, cur, plan_tgt, goal_pos, has_crumb, cfg):
        with self._cv:
            self._req = (owner, seq, _snapshot_map(omap), np.array(cur, dtype=np.float64),
                         np.array(plan_tgt, dtype=np.float64), np.array(goal_pos, dtype=np.float64),
                         bool(has_crumb), dict(cfg))
            self._cv.notify()

    def cancel_owner(self, owner):
        with self._cv:
            for attr in ('_req', '_req_wait'):
                req = getattr(self, attr)
                if req is not None and req[0] == owner:
                    setattr(self, attr, None)
            self._res.pop(owner, None)
            self._res_wait.pop(owner, None)
            # In-flight work may finish, but cannot publish after cancellation.
            if self.busy_owner == owner:
                self.busy_owner = None
            if self.busy_wait_owner == owner:
                self.busy_wait_owner = None

    def busy(self, owner):
        with self._cv:
            return self.busy_owner == owner or (self._req is not None and self._req[0] == owner)

    def take(self, owner):
        with self._cv:
            return self._res.pop(owner, None)

    def submit_wait_spot(self, owner, seq, omap, goal_pos, cur, need, nav_r, r_max):
        with self._cv:
            self._req_wait = (
                owner, seq, _snapshot_map(omap),
                np.array(goal_pos, dtype=np.float64),
                np.array(cur, dtype=np.float64),
                float(need), float(nav_r), float(r_max),
            )
            self._cv.notify()

    def busy_wait_spot(self, owner):
        with self._cv:
            return self.busy_wait_owner == owner or (self._req_wait is not None and self._req_wait[0] == owner)

    def take_wait_spot(self, owner):
        with self._cv:
            return self._res_wait.pop(owner, None)

    def _run(self):
        while True:
            req = None
            req_w = None
            with self._cv:
                while self._req is None and self._req_wait is None:
                    self._cv.wait()
                if self._req_wait is not None:
                    req_w, self._req_wait = self._req_wait, None
                    self.busy_wait_owner = req_w[0]
                elif self._req is not None:
                    req, self._req = self._req, None
                    self.busy_owner = req[0]
            if req_w is not None:
                owner, seq, omap, goal_p, cur_p, need, nav_r, r_max = req_w
                t0 = time.time()
                err = None
                try:
                    wp = omap.nearest_reachable_free_point(goal_p, cur_p, need, nav_r, r_max)
                except Exception as e:  # noqa: BLE001
                    wp = None
                    err = str(e)
                with self._cv:
                    self.last_wait_ms = (time.time() - t0) * 1e3
                    if self.busy_wait_owner == owner:
                        self._res_wait[owner] = (seq, goal_p, cur_p, wp, err)
                    self.busy_wait_owner = None
            if req is not None:
                owner, seq, omap, cur, tgt, goal, has_crumb, cfg = req
                t0 = time.time()
                try:
                    wps, status = plan_with_fallbacks(omap, cur, tgt, goal, has_crumb, cfg)
                except Exception as e:  # noqa: BLE001 - a planner bug must not kill the thread; step() holds
                    wps, status = [], 'error: %s' % e
                with self._cv:
                    self.last_ms = (time.time() - t0) * 1e3
                    if self.busy_owner == owner:
                        self._res[owner] = (seq, cur, tgt, wps, status)
                    self.busy_owner = None


_WORKER = None
_WORKER_LOCK = threading.Lock()
_OWNER_SEQ = [0]


def _plan_worker():
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = _PlanWorker()
        return _WORKER


class Return(object):
    """Transport-free RTH & Precision Landing state machine."""

    def __init__(self, heading, height=1.05, breadcrumbs=None, params=None,
                 resume_after_recover=False):
        cfg = dict(RTH_DEFAULTS)
        if params:
            cfg.update(params)
        self.cfg = cfg
        self.heading = float(heading)
        self.height = float(height)
        self.target_height = float(height)
        self.resume_after_recover = bool(resume_after_recover)

        self.phase = 'face'
        self.reason = ''
        self.prev_h = None
        self.fallback = False
        self._ekf_home_fallback = False
        self._landing_tier = None
        self.arrival = None
        self.lock = None
        self.lost = None
        self.map_lost = None
        self.events = []
        self._seen_events = 0

        # Outbound breadcrumbs stored as home-relative offsets [(dn, de), ...]
        # with index 0 = home (0, 0) and index -1 = outbound start.
        self._rel_crumbs = []
        self._crumb_idx = -1
        self._still = None              # (time, position, heading) since when the drone stands still
        self._skip_from = None          # metres from home along the breadcrumbs where a blocked one was skipped
        self._crumb_side = 0.0          # metres the drone is beside the breadcrumb line (drift)
        self._crumb_way = np.zeros(1)   # metres from home along the breadcrumbs, per breadcrumb
        if breadcrumbs:
            self.set_breadcrumbs(breadcrumbs)

        # Persistent local obstacle map & A* detour state.
        self._map = _ObstacleMap(
            res=cfg['grid_res_m'], ttl=cfg['grid_ttl_s'], soft_r=cfg['soft_standoff_m'])
        self._detour_wps = []
        self._seen = SeenGround()         # offboard_exec passes its own, filled since take-off (obs['seen_ground'])
        self._seen_shared = False
        self._seen_pos = None             # position in the frame of self._seen
        self._plan_last = None            # (unit vector of its first leg, metres to the target) of the last plan taken
        self._turn_back_t = None          # only plans that turn back since
        self._stall_t = None              # waiting for the planner since
        self._last_plan_t = -1e9
        self._plan_seq = 0
        self._home_blk_active = False
        self._home_wait_pt = None
        self._home_wp_best = None   # closest approach to the wait spot (m) and when (s): home_blocked_stuck_s
        self._home_wp_t = None
        self._home_wait_t = None
        self._home_blk_since = None
        self._cruise_set = False          # keep_higher_cruise applied on the first step (needs h)
        self._pad_available = bool(cfg['pad_available'])
        self._t3_desc = False             # Tier 3 descent under RTH control has started
        self._home_shift = np.zeros(2, dtype=np.float64)  # EKF error at home from the lidar snapshot (N, E)
        self._home_shift_locked = False
        self._acquire_home_shift = None
        self._home_pending = False        # snapshot matching but not locked yet
        self._map_owed_m = 0.0            # map correction the EKF has not taken yet
        self._owed_t = None               # over home since, with a correction owed
        self._pos_err_m = 0.0             # how far off home may be (offboard_exec.PositionError)
        self._srch_yaw = None             # last yaw of the turn that looks for the sheet
        self._srch_rad = 0.0
        self._srch_t = None               # the search began
        self._step_t = None               # last time step() ran
        with _WORKER_LOCK:
            _OWNER_SEQ[0] += 1
            self._plan_owner = _OWNER_SEQ[0]  # unique per Return (id() can be reused after GC)
        self._detour_announced = False
        self._dead_end_t = None
        self._wide_t, self._wide_d = None, 0.0      # start of the wide look, distance to home then
        self._best_goal_dist = None
        self._last_progress_t = None
        self._recover_verify_t = None
        self._climb_target = None
        self._climb_start_t = None
        self._align_start_t = None
        self._unk_t = self._unk_last = None         # unknown ahead: since when, last tick of it
        self._unk_said = False
        self._spot_seen = None                      # landing spot memory: per compass sector (time, clear m, N, E)
        self._spot_wait_t = self._spot_wait_last = None
        self._spot_wait_h = self._spot_blk_t = None
        self._spot_said = -1e9
        self._spot_clear_since = None
        self._spot_clear_n = 0
        self._fallback_start_t = None
        self._turn_dir = 0  # +1 CW / -1 CCW hysteresis latch across +-180 deg yaw branch cut
        self._turn_target = None  # 'transit' vs 'home_heading' so target switches clear latch cleanly

        # Telemetry snapshot for .offboard.json
        self.last_home_dist = None
        self.last_pad_locked = False
        self.last_pad_ids = []
        self.last_yaw_scale = 1.0
        self.last_yaw_mode = 'normal'
        self.last_yaw_bias_deg = 0.0
        self.last_tex_fresh = False
        self.last_corridor_mode = 'open'
        self._pos_blind_active = False
        self._vel_aided = False
        self._vel_aided_prev = False
        self._crab_announced = False
        self._prev_vxy = np.zeros(2, dtype=np.float64)
        self._prev_t = None
        self._wait_spot_seq = 0
        self._dyn_obs_now = []
        self._dyn_bin_mask = None
        self._last_ap = {'pos_blind': False, 'yaw_scale': 1.0, 'speed_scale': 1.0,
                         'tex_fresh': False, 'yaw_bias_rad': 0.0, 'ir_tex': None}

        # Shared pure-NumPy primitives from nav_primitives.py
        self._vel_filt = SmoothVelocityFilter()
        self._cbf = CbfQpSafetyFilter(
            hard_standoff=float(cfg['standoff_m']),
            gamma=float(cfg['cbf_gamma']),
            brake_accel=float(cfg['max_accel_xy_ms2']),
            obs_delay_s=float(cfg['obs_delay_s']),
            gamma_rec=float(cfg['cbf_gamma_rec']),
            wall_yield_m=float(cfg['orca_wall_yield_m']),
            drone_radius_m=float(cfg['swept_radius_m']),
            dyn_margin_m=float(cfg['orca_dyn_margin_m']),
        )
        self._orca = OrcaDynamicFilter(
            drone_radius=float(cfg['swept_radius_m']),
            dyn_margin=float(cfg['orca_dyn_margin_m']),
            time_horizon=float(cfg['orca_time_horizon_s']),
            responsibility=1.0,
        )
        self._byst_tracker = LidarBystanderTracker(
            min_speed_ms=float(cfg['byst_min_speed_ms']),
        )
        self._active_yaw = ActivePerceptionYaw(
            yaw_q_high=float(cfg['yaw_q_high']),
            yaw_q_low=float(cfg['yaw_q_low']),
            yaw_feat_high=float(cfg['yaw_feat_high']),
            yaw_feat_low=float(cfg['yaw_feat_low']),
            yaw_min_scale=float(cfg['yaw_min_scale']),
            tex_yaw_high=float(cfg['tex_yaw_high']),
            tex_speed_high=float(cfg['tex_speed_high']),
        )

    def _compute_yaw_policy(self, pos_source, vio_quality, n_feat,
                            ir_tex=None, now_t=None, yaw=None, yaw_rate_hint=0.0, vel_aided=False):
        """Perception-aware yaw policy via shared ActivePerceptionYaw + Handover #2 blind-turn freeze.

        Returns (pos_blind, src_lower, yaw_scale, vio_marginal).
        When pos_source is None and ir_tex is None/stale, returns (False, None, 1.0, False).
        """
        cfg = self.cfg
        ap = self._active_yaw.evaluate(
            pos_source=pos_source,
            vio_quality=vio_quality,
            n_feat=n_feat,
            ir_tex=ir_tex,
            now_t=now_t,
            yaw=yaw,
            yaw_rate_hint=yaw_rate_hint,
            perception_aware=bool(cfg['perception_aware_yaw']),
            freeze_on_loss=bool(cfg['freeze_yaw_on_pos_loss']),
        )
        self._vel_aided = bool(vel_aided and ap['pos_blind'] and ap['src_l'] in ('none', 'holdover'))
        if self._vel_aided:
            ap = dict(ap, pos_blind=False, vio_marginal=False, tex_fresh=False,
                      yaw_scale=float(cfg['vel_aided_yaw_scale']))
        self._last_ap = ap
        return ap['pos_blind'], ap['src_l'], float(ap['yaw_scale']), bool(ap['vio_marginal'])

    def _note_plan(self, cur, wps, tgt):
        d = np.asarray(wps[0], dtype=np.float64)[:2] - cur
        n = vec_norm(d)
        if n > 0.10:
            self._plan_last = (d / n, _way_m(cur, wps) + vec_norm(np.asarray(wps[-1], dtype=np.float64)[:2] - tgt))
            self._turn_back_t = None

    def _turns_back(self, t, cur, wps, tgt):
        """True while a plan that turns back and is much longer than the last one has to wait (turn_back_wait_s)."""
        wait = float(self.cfg['turn_back_wait_s'])
        if wait <= 0.0 or self._plan_last is None:
            return False
        u, length = self._plan_last
        way = _way_m(cur, wps) + vec_norm(np.asarray(wps[-1], dtype=np.float64)[:2] - tgt)
        # by its first 0.6 m: the first waypoint can be one cell away
        if float(np.dot(u, point_along(cur, wps, 0.60) - cur)) >= 0.0 or way < 1.5 * length + 1.0:
            return False
        if self._turn_back_t is None or t < self._turn_back_t:
            self._turn_back_t = t
        return t - self._turn_back_t < wait

    def _dwa_local_glide(self, step_vec, spd, dirs, bins_arr, clear, standoff):
        """DWA-style 7-ray forward tangential glide when a detour corner pinches straight clearance.

        Evaluates [-45..+45 deg] candidates in one vectorized corridor_clearance_multi() call and
        strictly enforces >= standoff clearance so the 20 Hz safety shield never deadlocks on corners.
        """
        n_v = vec_norm(step_vec)
        if n_v < 1e-4 or spd <= 1e-3:
            return limit(step_vec * 0.90, spd)
        u_goal = step_vec / n_v
        s_nom, unk_nom = corridor_clearance(dirs, bins_arr, clear, u_goal, standoff)
        if unk_nom or s_nom >= 0.40:
            return limit(step_vec * 0.90, spd)
        angs = np.radians(np.array([-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0], dtype=np.float64))
        ca = np.cos(angs)
        sa = np.sin(angs)
        U = np.column_stack((u_goal[0] * ca - u_goal[1] * sa,
                             u_goal[0] * sa + u_goal[1] * ca))
        s_arr, unk_arr = corridor_clearance_multi(dirs, bins_arr, clear, U, standoff)
        prev_n = vec_norm(self._prev_vxy)
        prev_u = (self._prev_vxy / prev_n) if prev_n > 0.05 else u_goal
        best_j = -1
        best_score = -1e9
        for j in range(len(angs)):
            if unk_arr[j] or s_arr[j] <= max(s_nom + 0.08, 0.22):
                continue
            sc = (1.6 * min(float(s_arr[j]), 2.5)
                  + 1.2 * float(np.dot(U[j], u_goal))
                  + 0.4 * float(np.dot(U[j], prev_u)))
            if sc > best_score:
                best_score = sc
                best_j = j
        if best_j >= 0:
            return U[best_j] * min(float(spd), max(0.0, float(s_arr[best_j]) * 0.85))
        return limit(step_vec * 0.90, spd)

    def _yaw_cmd_with_hysteresis(self, err, max_rate, target_mode=None,
                                 yaw=None, ir_tex=None, now_t=None):
        """Hysteretic S1 yaw-rate command with L1 richness-guided large-turn direction.

        Latches a monotonic turn direction (+1 CW / -1 CCW) when |err| >= 2.35 rad (135 deg)
        or >= 2.00 rad (115 deg) with fresh texture richness; choose_turn_dir takes the
        shortest turn for |err| < turn_branch_deg (160 deg) and only breaks the +-180 deg
        branch cut toward the richer visual hemisphere at >= 160 deg.
        """
        try:
            err_f = float(err)
            mr_f = float(max_rate)
        except (TypeError, ValueError):
            return 0.0
        if not (math.isfinite(err_f) and math.isfinite(mr_f)) or mr_f <= 0.0:
            return 0.0
        if target_mode is not None and target_mode != self._turn_target:
            self._turn_dir = 0
            self._turn_target = target_mode
        if abs(err_f) >= 2.35 or (abs(err_f) >= 2.00 and self._turn_dir == 0
                                  and ir_tex is not None and yaw is not None):
            if self._turn_dir == 0:
                if yaw is not None:
                    self._turn_dir = self._active_yaw.choose_turn_dir(
                        yaw, err_f, ir_tex=ir_tex, now_t=now_t)
                else:
                    self._turn_dir = 1 if err_f >= 0.0 else -1
            return float(self._turn_dir * mr_f)
        if abs(err_f) < 2.00:
            self._turn_dir = 0
        if self._turn_dir != 0:
            return float(self._turn_dir * mr_f)
        return float(np.clip(err_f, -mr_f, mr_f))

    def set_breadcrumbs(self, breadcrumbs, home_ne=None):
        """Load outbound NED breadcrumbs [(n0, e0), ...]; index 0 is home."""
        if not breadcrumbs or len(breadcrumbs) < 2:
            self._rel_crumbs = []
            self._crumb_idx = -1
            return
        origin = np.asarray(home_ne if home_ne is not None else breadcrumbs[0], dtype=np.float64)[:2]
        if not np.isfinite(origin).all():
            return
        pts = []
        for p in breadcrumbs:
            arr = np.asarray(p, dtype=np.float64)[:2]
            if np.isfinite(arr).all():
                pts.append(arr - origin)
        if len(pts) >= 2:
            # Ensure index 0 is home (0, 0).
            if vec_norm(pts[0]) > 0.20:
                pts.insert(0, np.zeros(2, dtype=np.float64))
            self._rel_crumbs = pts
            self._crumb_idx = len(pts) - 1
            self._crumb_way = np.concatenate([[0.0], np.cumsum([vec_norm(b - a) for a, b in zip(pts, pts[1:])])])

    def _way_left(self, cur, distance):
        """Metres still to fly home along the breadcrumbs (straight line without them). Progress is measured on this: a
        route round a corner first leads away from home, and by straight line that looked like a dead end after 36 s
        (110 m building, 2026-12-23)."""
        k = self._crumb_idx
        if not self._rel_crumbs or k <= 0:
            return distance
        return vec_norm(self._rel_crumbs[k] - cur) + float(self._crumb_way[k])

    def _emit(self, msg):
        if not self.events or self.events[-1] != msg:
            self.events.append(msg)

    def stop(self, reason):
        if _WORKER is not None:
            _WORKER.cancel_owner(self._plan_owner)
        self.phase = 'hold'
        self.reason = str(reason)
        self._prev_vxy = np.zeros(2, dtype=np.float64)
        self._vel_filt.reset(np.zeros(3, dtype=np.float64))
        return np.zeros(4, dtype=np.float64)

    def status_dict(self):
        return {
            'phase': self.phase,
            'reason': self.reason,
            'fallback': bool(self.fallback),
            'landing_tier': self._landing_tier,
            'home_dist_m': None if self.last_home_dist is None else round(float(self.last_home_dist), 3),
            'pad_locked': bool(self.last_pad_locked),
            'pad_ids': list(self.last_pad_ids),
            'detour_active': self.phase in ('detour', 'climb_over'),
            'yaw_scale': round(float(self.last_yaw_scale), 3),
            'yaw_mode': str(self.last_yaw_mode),
            'yaw_bias_deg': round(float(self.last_yaw_bias_deg), 2),
            'tex_fresh': bool(self.last_tex_fresh),
            'dynamic_obs_n': len(self._dyn_obs_now),
            'corridor_mode': str(self.last_corridor_mode),
            'home_shift': [round(float(self._home_shift[0]), 3), round(float(self._home_shift[1]), 3)],
            'home_pending': bool(self._home_pending),
            'crumb': ([int(self._crumb_idx)] + [round(float(x), 2) for x in self._rel_crumbs[self._crumb_idx]]
                      if self._rel_crumbs and self._crumb_idx >= 0 else None),
            'detour': [[round(float(w[0]), 1), round(float(w[1]), 1)] for w in self._detour_wps[:4]],
            'no_way_s': None if self._dead_end_t is None or self._prev_t is None else round(self._prev_t - self._dead_end_t, 1),
            'events': list(self.events),
        }

    def _select_breadcrumb_target(self, cur, goal_pos, dirs, bins, clear, standoff):
        """Return active waypoint from outbound breadcrumbs with safe shortcutting."""
        if not self._rel_crumbs or self._crumb_idx < 0:
            return None
        # Advance past already-reached breadcrumbs.
        k = self._crumb_idx
        self._crumb_side = 0.0
        since = 2.0 * float(self._crumb_way[-1] - self._crumb_way[k])   # flown since this crumb was laid
        ahead = min(self.cfg['breadcrumb_ahead_max_m'], self.cfg['breadcrumb_reach_pct'] * since)
        if k > 0 and ahead > self.cfg['breadcrumb_reach_m']:
            # Which crumb is the drone level with? Aim at the one `ahead` metres further along.
            lo = max(0, k - 10)
            d = [vec_norm(c - cur) for c in self._rel_crumbs[lo:k + 1]]
            n = lo + int(np.argmin(d))
            if d[n - lo] <= max(self.cfg['breadcrumb_drift_max_m'],
                                min(self.cfg['breadcrumb_drift_cap_m'], self.cfg['breadcrumb_drift_max_pct'] * since)):
                self._crumb_side = d[n - lo]
                while k > 0 and self._crumb_way[n] - self._crumb_way[k] < ahead:
                    k -= 1
                self._crumb_idx = min(k, self._crumb_idx)
        while self._crumb_idx > 0 and vec_norm(self._rel_crumbs[self._crumb_idx] - cur) < self.cfg['breadcrumb_reach_m']:
            self._crumb_idx -= 1
        # A breadcrumb laid closer to a wall than RTH may fly cannot be reached. Beside it is enough, else RTH stops there and gives
        # up (2026-12-23, simulated room: way out 0.95 m from a wall, 8 of 8 RTHs ended in "route blocked").
        if self._crumb_idx > 0 and vec_norm(self._rel_crumbs[self._crumb_idx] - cur) < self.cfg['breadcrumb_wall_reach_m']:
            pts = self._map._hit_centres(real_only=True)
            while (pts is not None and self._crumb_idx > 0
                    and vec_norm(self._rel_crumbs[self._crumb_idx] - cur) < self.cfg['breadcrumb_wall_reach_m']
                    and self._map.clearance_at(self._rel_crumbs[self._crumb_idx], pts) < standoff):
                self._crumb_idx -= 1
        # Try shortcutting to an earlier breadcrumb (closer to home) if directly clear
        # (lowest index = closest to home wins; all candidates checked in one vectorised pass).
        if self._crumb_idx > 0:
            cands = np.array([goal_pos] + [self._rel_crumbs[j] for j in range(1, self._crumb_idx)],
                             dtype=np.float64)
            vecs = cands - cur
            dists = np.hypot(vecs[:, 0], vecs[:, 1])
            for j in np.flatnonzero(dists < 0.05)[:1]:
                self._crumb_idx = int(j)
                return cands[j]
            sel = np.flatnonzero(dists <= 4.5)
            if sel.size:
                s_max, unk = corridor_clearance_multi(dirs, bins, clear, vecs[sel] / dists[sel, None],
                                                      standoff + 0.05)
                ok = (~unk) & (s_max >= dists[sel] + 0.15)
                if ok.any():
                    j = int(sel[np.flatnonzero(ok)[0]])
                    self._crumb_idx = j
                    return cands[j]
        return goal_pos if self._crumb_idx == 0 else self._rel_crumbs[self._crumb_idx]

    def _spot_verified(self, t):
        """Return True iff 360-deg lidar+depth landing spot stayed clear for >= spot_verify_s (>= 2 ticks)."""
        if self._spot_clear_since is None or self._spot_clear_n < 2:
            return False
        return (float(t) - self._spot_clear_since) >= float(self.cfg['spot_verify_s']) - 1e-6

    def _handle_dead_end(self, t, h, overhead, reason_detail):
        """Backtrack if possible, climb over ONLY if overhead=True, else hold."""
        if overhead and h + 0.15 < self.cfg['max_climb_over_h_m']:
            self._climb_target = min(h + self.cfg['climb_over_step_m'],
                                     self.cfg['max_climb_over_h_m'])
            self.target_height = self._climb_target
            self.phase = 'climb_over'
            self._climb_start_t = t
            self._detour_wps = []
            self._last_progress_t = t
            self._emit('climb-over detour to %.2f m' % self._climb_target)
            return np.array([0.0, 0.0, -self.cfg['climb_speed_ms'], 0.0], dtype=np.float64)
        return self.stop(reason_detail)

    def forget_obstacles(self, step_ne=(0.0, 0.0)):
        """After a step of the position estimate the marks lie beside the walls, and the error the lidar pictures measured at home has
        grown by the step. Kept as it was, RTH landed 0.6 m beside home after the EKF had gone back to its source (2026-12-24)."""
        if self._home_shift_locked:
            self._home_shift = self._home_shift + np.array(step_ne, dtype=np.float64)
        self._map.cells.clear()
        self._detour_wps = []
        self._plan_seq += 1             # a plan still being worked on is from the old map

    def _rebase_after_gap(self, t):
        """step() was not called for a while (position lost: offboard_exec holds, then goes on): that time counts for no timer.
        After 45 s RTH resumed and gave up in the same tick, 'route blocked (stagnation)' (2026-12-24)."""
        gap = 0.0 if self._step_t is None else t - self._step_t
        self._step_t = t
        if gap <= 1.0:
            return
        for a in ('arrival', 'lost', 'map_lost', 'until', '_dead_end_t', '_wide_t', '_last_progress_t', '_recover_verify_t', '_climb_start_t',
                  '_align_start_t', '_fallback_start_t', '_home_wp_t', '_home_wait_t', '_home_blk_since', '_owed_t',
                  '_turn_back_t', '_stall_t', '_srch_t'):
            if getattr(self, a, None) is not None:
                setattr(self, a, getattr(self, a) + gap)
        self._still = None
        self._spot_clear_since, self._spot_clear_n = None, 0        # look at the spot again
        self.prev_h = None                                          # it may have sunk or climbed a little: no range edge
        self._prev_vxy = np.zeros(2, dtype=np.float64)              # it stood still
        self._vel_filt.reset(np.zeros(3, dtype=np.float64))

    def _wait_unknown(self, t):
        """The way ahead is not measured: stand still, and go on as soon as it is. Until 2026-12-24 RTH held for good after block_hold_s: on the
        second flight that day it stopped 4.9 m from home, had full sight again 6 s later and still did not move."""
        if self._unk_last is None or not 0.0 <= t - self._unk_last <= 1.0:
            self._unk_t, self._unk_said = t, False
        else:
            self._shift_timers(t - self._unk_last)      # no progress while it cannot see is no stagnation
        self._unk_last = t
        self._still = None
        if not self._unk_said and t - self._unk_t > self.cfg['block_hold_s']:
            self._unk_said = True
            self._emit('forward sector unknown: waiting until the way ahead is measured')

    def _shift_timers(self, dt):
        for a in ('_last_progress_t', '_dead_end_t', '_wide_t', '_home_wp_t', '_home_wait_t', '_fallback_start_t'):
            if getattr(self, a, None) is not None:
                setattr(self, a, getattr(self, a) + dt)

    def _spot_clear(self, t, cur, yaw, bins_arr, clear, live):
        """(ok, nearest) for the landing spot. ok: every sector is clear by standoff_m, measured now or a short time ago
        (spot_mem_s). nearest: (m, body deg, seen now) of the nearest thing closer than that, None when only sight is missing.
        live: the bins without the depth memory."""
        need = self.cfg['standoff_m']
        known = bins_arr != UNKNOWN_CM
        if self._spot_seen is None:
            self._spot_seen = np.full((NB, 4), -1e9)
        mem = self._spot_seen
        if mem[:, 0].max() > t + 0.05:                  # the clock went back
            mem[:] = -1e9
        idx = (np.arange(NB) + int(round(math.degrees(yaw) / (360.0 / NB)))) % NB
        k = idx[known]
        mem[k, 0], mem[k, 1], mem[k, 2], mem[k, 3] = t, clear[known], cur[0], cur[1]
        waited = 0.0 if self._spot_wait_t is None else t - self._spot_wait_t
        age = self.cfg['spot_mem_long_s'] if waited > self.cfg['spot_wait_long_s'] else self.cfg['spot_mem_s']
        m = mem[idx]
        moved = np.hypot(m[:, 2] - cur[0], m[:, 3] - cur[1])
        ok = (t - m[:, 0] <= age) & (moved <= self.cfg['spot_mem_move_m']) & (m[:, 1] - moved >= need)
        close = np.flatnonzero(known & (clear < need))
        near = None
        if close.size:
            j = int(close[np.argmin(clear[close])])
            near = (float(clear[j]), int(round(j * 360.0 / NB)), bool(np.all(live[close] * 0.01 < need)))
        return bool(ok.all()), near

    def _wait_spot(self, t, h, near):
        """Hover over home, height kept, until the landing spot is seen clear."""
        if self._spot_wait_last is None or not 0.0 <= t - self._spot_wait_last <= 1.0:
            self._spot_wait_t, self._spot_wait_h = t, h
        else:
            self._shift_timers(t - self._spot_wait_last)
        self._spot_wait_last = t
        if near is None:
            self._spot_blk_t = None
        elif self._spot_blk_t is None or t < self._spot_blk_t:
            self._spot_blk_t = t
        if near and (not near[2] or t - self._spot_blk_t > self.cfg['spot_block_hold_s']):
            return self.stop('landing spot blocked: something %.1f m away at %d deg' % near[:2])
        if t - self._spot_wait_t > 1.0 and not 0.0 <= t - self._spot_said <= 20.0:
            self._spot_said = t
            self._emit('landing spot not clear, waiting: ' + (
                'something %.1f m away at %d deg' % near[:2] if near else 'the lidar does not see all around'))
        self._prev_vxy = np.zeros(2, dtype=np.float64)
        up = max(self._spot_wait_h, self.cfg['fallback_min_hover_h_m']) if self.phase == 'acquire' else self._spot_wait_h
        turn = near is None and t - self._spot_wait_t > self.cfg['spot_turn_after_s'] and h >= self.cfg['fallback_min_hover_h_m']
        return np.array([0.0, 0.0, float(np.clip(0.6 * (h - up), -0.20, 0.20)),
                         math.radians(self.cfg['pad_search_rate_deg_s']) if turn else 0.0], dtype=np.float64)

    def _pad_goal(self, fix):
        """(N, E) from the drone to the sheet, None without a usable fix."""
        try:
            g = np.array([float(fix['n']), float(fix['e'])], dtype=np.float64) if fix and fix.get('locked') else None
        except (KeyError, TypeError, ValueError):
            return None
        if g is None or not np.isfinite(g).all() or vec_norm(g) > self.cfg['pad_max_offset_m']:
            return None
        return g

    def _search_time_left(self, t):
        return self._srch_t is None or t - self._srch_t < self.cfg['pad_search_max_s']

    def _search_turn(self, t, v, yaw, goal, dirs, bins_arr, clear):
        """One tick of the turn on the spot that looks for the sheet (pad_search_*)."""
        cfg = self.cfg
        if self._srch_t is None or t < self._srch_t:
            self._srch_t = t
        if self._srch_yaw is None:
            self._emit('home may be %.1f m off and no sheet in view: turning once to look for it' % self._pos_err_m)
        else:
            self._srch_rad += max(0.0, (yaw - self._srch_yaw + math.pi) % (2.0 * math.pi) - math.pi)
        self._srch_yaw = yaw
        v[:2] = limit(goal * 0.8, cfg['land_xy_speed_ms'])
        v[2] = 0.0
        v, _, _ = self._apply_safety_shield(v, dirs, bins_arr, clear, cfg['standoff_m'])
        v[3] = math.radians(cfg['pad_search_rate_deg_s'])
        self._prev_vxy = v[:2].copy()
        return v

    def _apply_safety_shield(self, v, dirs, bins, clear, standoff,
                             yaw=None, cur=None, dynamic_obs=None, mask_bins=None,
                             vmax=None):
        """20 Hz reactive swept-corridor safety shield (always runs last).

        Combines strict UNKNOWN (65535) forward-cone gating with CbfQpSafetyFilter
        (opposing-wall midpoint yield + dynamic C3BF/ORCA half-planes).
        """
        cfg = self.cfg
        speed = vec_norm(v[:2])
        if speed > 1e-3:
            u = v[:2] / speed
            if unknown_ahead(dirs, bins, u):
                v[:2] = 0.0
                return v, 0.0, True

        if cfg['use_cbf_shield'] and yaw is not None and math.isfinite(float(yaw)):
            self._cbf.hard_standoff = float(standoff)
            self._cbf.brake_accel = max(0.2, float(cfg['max_accel_xy_ms2']))
            eff_vmax = float(vmax) if (vmax is not None and math.isfinite(float(vmax))) else max(
                float(cfg['cruise_speed_ms']), speed, float(cfg['orca_evade_speed_ms']) if dynamic_obs else 0.0)
            orca_lines = ()
            if dynamic_obs and cur is not None and cfg['use_dynamic_orca']:
                orca_lines = self._orca.build_lines(
                    cur, self._prev_vxy, dynamic_obs, v_nom_ne=v[:2])
            v_xy_out, _emerg, unk_cbf, _act = self._cbf.filter_vel_ned(
                v[:2], float(yaw), bins, eff_vmax,
                extra_lines=orca_lines,
                mask_bins=mask_bins,
                dynamic_obs=dynamic_obs if cfg['use_dynamic_orca'] else None,
                pos_ne=cur,
            )
            v[:2] = v_xy_out
            if _emerg and float(np.min(np.where(bins != UNKNOWN_CM, clear, np.inf))) < standoff - 0.10:
                v[2] = 0.0
            sp_out = vec_norm(v[:2])
            if sp_out > 1e-3:
                s_max, blk_unk = corridor_clearance(dirs, bins, clear, v[:2] / sp_out, standoff)
                return v, s_max, bool(unk_cbf or blk_unk)
            return v, 8.0, bool(unk_cbf)

        known = bins != UNKNOWN_CM
        if np.any(known):
            known_clear = np.where(known, clear, np.inf)
            nearest = int(np.argmin(known_clear))
            if float(known_clear[nearest]) < standoff:
                inside = known & (clear < standoff)
                weights = (standoff - clear[inside])[:, None]
                push = -np.sum(dirs[inside] * weights, axis=0)
                pn = vec_norm(push)
                if pn > 1e-6:
                    u_push = push / pn
                    s_push, unk_push = corridor_clearance(dirs, bins, clear, u_push, standoff * 0.85)
                    if not unk_push and s_push > -0.05:
                        v[:2] = u_push * min(0.14, max(0.06, 0.35 * (standoff - float(known_clear[nearest]))))
                    else:
                        v[:2] = 0.0
                else:
                    v[:2] = 0.0
                v[2] = 0.0
                return v, 0.0, False

        if speed > 1e-3:
            u = v[:2] / speed
            s_max, blocked_unk = corridor_clearance(dirs, bins, clear, u, standoff)
            v[:2] = limit(v[:2], max(0.0, s_max * 0.85))
            return v, s_max, blocked_unk
        return v, 8.0, False

    def step(self, t, home, yaw, h, bins, mapped=None, fix=None, fresh=True,
             pilot=False, overhead=False, pos_source=None, vio_quality=None, n_feat=None,
             ir_tex=None, dynamic_obs=None, vel_aided=False):
        """Compute 20 Hz NED velocity command [vn, ve, vd, yaw_rate].

        home and mapped point from current IMU to home in N,E metres.
        bins are 72 obstacle_px4 body-FRD centimetres (65535 = unknown).
        pos_source / vio_quality / n_feat / ir_tex (optional): supervisor pose source, VIO health,
        and .ir_texture.json richness dict for L1-L4 active-perception yaw scheduling.
        dynamic_obs (optional): external moving obstacles for ORCA + Dynamic C3BF (else 10 Hz lidar tracker).
        """
        cfg = self.cfg
        if pilot:
            self.phase = 'cancel'
            self.reason = 'pilot takeover'
        if self.phase in ('hold', 'land', 'cancel'):
            self._prev_vxy = np.zeros(2, dtype=np.float64)
            self._vel_filt.reset(np.zeros(3, dtype=np.float64))
            return np.zeros(4, dtype=np.float64)

        # Track pad telemetry snapshot.
        self.last_pad_locked = bool(fix and fix.get('locked'))
        self.last_pad_ids = list(fix.get('ids', [])) if fix else []

        if (not fresh or home is None or bins is None or len(bins) != NB
                or len(home) < 2
                or not np.isfinite([self.height, self.target_height, self.heading]).all()):
            return self.stop('stale or invalid inputs')
        try:
            if (not np.isfinite([float(home[0]), float(home[1]), float(yaw), float(h), float(t)]).all()
                    or not np.isfinite(np.asarray(bins, dtype=np.float64)).all()
                    or float(h) < 0.12):
                return self.stop('stale or invalid inputs')
            if mapped is not None:
                if len(mapped) < 2 or not np.isfinite([float(mapped[0]), float(mapped[1])]).all():
                    return self.stop('stale or invalid inputs')
        except (TypeError, ValueError, IndexError):
            return self.stop('stale or invalid inputs')
        self._rebase_after_gap(t)
        if t < self._last_plan_t:
            self._last_plan_t = -1e9
        if self._prev_t is not None and t < self._prev_t - 0.5:
            self._prev_t = t
            self._map.cells.clear()
            self._map.last_t = -1e9
            self._byst_tracker.reset()
            self._orca.reset()
            self._vel_filt.reset(self._prev_vxy.tolist() + [0.0])
        # Rebase any active timer stamped in the future so backward clock jumps
        # (e.g. -500 s NTP/FC reboot) never trap acquire / timeout / recovery timers.
        for _attr in ('arrival', '_dead_end_t', '_wide_t', '_last_progress_t',
                      'lost', 'map_lost', '_recover_verify_t',
                      '_climb_start_t', '_align_start_t', '_spot_clear_since',
                      '_fallback_start_t'):
            _tv = getattr(self, _attr, None)
            if _tv is not None and _tv > t + 0.05:
                setattr(self, _attr, t)
        if self.phase == 'recover' and getattr(self, 'until', None) is not None:
            if self.until > t + cfg['recover_timeout_s'] + 0.5:
                self.until = t + cfg['recover_timeout_s']

        # Range-discontinuity recovery climb (ONLY when overhead clearance is verified).
        if self.phase == 'recover':
            if not overhead or t >= self.until:
                return self.stop('range edge')
            if h >= self.target:
                if self.resume_after_recover:
                    self.phase = 'recover_verify'
                    self._recover_verify_t = t
                    self.prev_h = h
                    return np.zeros(4, dtype=np.float64)
                return self.stop('range edge')
            self.prev_h = h
            return np.array([0.0, 0.0, -cfg['climb_speed_ms'], 0.0], dtype=np.float64)

        if self.phase == 'recover_verify':
            if self.prev_h is not None and abs(h - self.prev_h) > 0.04:
                return self.stop('range unstable after recovery')
            self.prev_h = h
            if t - self._recover_verify_t >= 1.0:
                if fix and fix.get('locked'):
                    self._emit('range stable and pad relocked, resuming acquire')
                    self.phase = 'acquire'
                    self.arrival = t
                    self._acquire_home_shift = self._home_shift.copy()
                else:
                    return self.stop('range edge, no central floor lock')
            return np.zeros(4, dtype=np.float64)

        if (self.phase == 'descend' and self.prev_h is not None
                and abs(h - self.prev_h) > cfg['range_jump_m']):
            self._spot_clear_since = None
            self._spot_clear_n = 0
            if not overhead:
                return self.stop('range edge, overhead unknown')
            self.phase = 'recover'
            self.target = h + cfg['recover_climb_m']
            self.until = t + cfg['recover_timeout_s']
            self._emit('range jump %.2f m -> %.2f m, climbing %.2f m' % (
                self.prev_h, h, cfg['recover_climb_m']))
            self.prev_h = h
            return np.zeros(4, dtype=np.float64)

        if (self.phase == 'acquire' and self.prev_h is not None
                and abs(h - self.prev_h) > cfg['range_jump_m'] + 0.03):
            # Range discontinuity before descent: wait/reject rather than descending onto edge.
            self._spot_clear_since = None
            self._spot_clear_n = 0
            self.prev_h = h
            return self.stop('range edge at acquire')

        self.prev_h = h
        if not self._cruise_set:
            self._cruise_set = True
            if cfg['keep_higher_cruise'] and math.isfinite(h) and self.phase == 'face':
                hh = min(max(self.height, h), cfg['max_cruise_height_m'])
                if abs(hh - self.height) > 0.01:
                    self._emit('cruise height %.2f m (requested %.2f m, now %.2f m)' % (hh, self.height, h))
                self.height = hh
                self.target_height = hh
        v = np.zeros(4, dtype=np.float64)
        angles = yaw + _BIN_ANGLES
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))
        bins_arr = np.asarray(bins, dtype=np.int64)
        clear = np.where(bins_arr == UNKNOWN_CM, 0.0, bins_arr * 0.01)

        home_vec = np.asarray(home, dtype=np.float64)[:2]
        cur = -home_vec  # Current position in continuous EKF home frame.
        goal_vec = np.asarray(mapped if mapped is not None else home_vec, dtype=np.float64)[:2]
        goal_pos = cur + goal_vec  # Target home point in current EKF frame.
        distance = vec_norm(goal_vec)
        self.last_home_dist = distance

        # Track moving bystanders BEFORE updating _map so confirmed walking humans are
        # avoided via ORCA + Dynamic C3BF and NEVER stamped permanently as static walls.
        self._dyn_obs_now = []
        self._dyn_bin_mask = None
        bins_for_map = bins_arr
        if cfg['use_dynamic_orca'] and self.phase in ('face', 'retrace', 'return', 'detour', 'climb_over', 'align'):
            if dynamic_obs is not None:
                self._dyn_obs_now = list(dynamic_obs)
                if self._dyn_obs_now:
                    mask_d = np.zeros(NB, dtype=np.bool_)
                    b_valid = (bins_arr != UNKNOWN_CM)
                    for ob in self._dyn_obs_now:
                        if not isinstance(ob, dict):
                            continue
                        ob_pn, ob_pe = ob.get('pn'), ob.get('pe')
                        ob_r = ob.get('r', 0.30)
                        if ob_pn is None or ob_pe is None or not np.isfinite([float(ob_pn), float(ob_pe), float(ob_r)]).all():
                            continue
                        dn = float(ob_pn) - float(cur[0])
                        de = float(ob_pe) - float(cur[1])
                        dc = math.hypot(dn, de)
                        br = max(0.05, float(ob_r))
                        if dc > 0.1:
                            b_ang = math.atan2(de, dn)
                            half_a = math.asin(min(1.0, (br + 0.15) / max(dc, br + 0.16))) + math.radians(6.0)
                            da = np.abs((angles - b_ang + math.pi) % (2.0 * math.pi) - math.pi)
                            mask_d |= b_valid & (da <= half_a) & (np.abs(clear - (dc - br)) <= 0.65)
                    self._dyn_bin_mask = mask_d
            else:
                self._dyn_obs_now, self._dyn_bin_mask = self._byst_tracker.update(t, cur, yaw, bins_arr)
            if self._dyn_bin_mask is not None and np.any(self._dyn_bin_mask):
                bins_for_map = bins_arr.copy()
                bins_for_map[self._dyn_bin_mask] = UNKNOWN_CM
                if self._dyn_obs_now:
                    trail_pts = self._byst_tracker.trail_points(self._dyn_obs_now)
                    if not trail_pts:
                        for ob in self._dyn_obs_now:
                            if isinstance(ob, dict) and np.isfinite([float(ob.get('pn', np.nan)), float(ob.get('pe', np.nan))]).all():
                                for bs in (0.0, 0.25, 0.50):
                                    trail_pts.append((
                                        float(ob['pn']) - bs * float(ob.get('vn', 0.0)),
                                        float(ob['pe']) - bs * float(ob.get('ve', 0.0)),
                                        max(0.24, float(ob.get('r', 0.30))),
                                    ))
                    self._map.carve_dynamic_trail(trail_pts, extra_r=0.30)

        # Update persistent 2D obstacle map during transit + align, and ALWAYS project
        # remembered depth-only cells (low tables) onto side/rear bins through landing!
        if self.phase in ('face', 'retrace', 'return', 'detour', 'climb_over', 'align'):
            self._map.update(t, cur, yaw, bins_for_map, clear)
        if self.phase in ('face', 'retrace', 'return', 'detour', 'climb_over', 'align', 'acquire', 'descend'):
            bins_arr, clear = self._map.merge_depth_memory(t, cur, yaw, bins_arr, clear)

        if not self._seen_shared:
            self._seen_pos = cur
            self._seen.update(t, cur, yaw, h, bins_for_map)

        # Controlled climb-over phase (only reachable when overhead=True).
        if self.phase == 'climb_over':
            if not overhead:
                return self.stop('climb-over aborted, overhead unknown')
            if self._climb_start_t is None or t < self._climb_start_t:
                self._climb_start_t = t
            if (t - self._climb_start_t) > cfg['climb_over_timeout_s']:
                return self.stop('climb-over timeout')
            if h >= self._climb_target - 0.05:
                self.phase = 'return'
                self._climb_start_t = None
                self._map.cells.clear()
                self._detour_wps = []
                self._last_plan_t = -1e9
                self._last_progress_t = t
                return np.zeros(4, dtype=np.float64)
            v[2] = -cfg['climb_speed_ms']
            v, _, _ = self._apply_safety_shield(v, dirs, bins_arr, clear, cfg['standoff_m'], yaw=yaw, cur=cur)
            self._prev_vxy = v[:2].copy()
            return v

        # Compute perception-aware yaw authority and Handover #2 blind-turn freeze state.
        pos_blind, src_l, yaw_scale, vio_marginal = self._compute_yaw_policy(
            pos_source, vio_quality, n_feat,
            ir_tex=ir_tex, now_t=t, yaw=yaw, yaw_rate_hint=float(self._turn_dir), vel_aided=vel_aided)
        if self._vel_aided != self._vel_aided_prev:
            self._vel_aided_prev = self._vel_aided
            if self._vel_aided:
                self._emit('position lost (%s): going on slowly on belly velocity' % src_l)
        eff_yaw_max = cfg['yaw_rate_max_rads'] * yaw_scale
        self.last_yaw_scale = yaw_scale
        self.last_tex_fresh = bool(self._last_ap.get('tex_fresh', False))
        self.last_yaw_bias_deg = 0.0
        if pos_blind:
            self.last_yaw_mode = 'frozen_blind'
            if not self._pos_blind_active:
                self._pos_blind_active = True
                self._emit('position lost (%s): holding yaw until position returns' % src_l)
            # Pause progress / alignment / wait timers while blind so brief holdover never falsely times out.
            dt_pause = 0.05 if self._prev_t is None else max(0.0, min(0.25, float(t) - self._prev_t))
            for _pa in ('_last_progress_t', '_align_start_t', '_home_wp_t', '_home_wait_t'):
                _pv = getattr(self, _pa, None)
                if _pv is not None:
                    setattr(self, _pa, _pv + dt_pause)
        else:
            if self._pos_blind_active:
                self._pos_blind_active = False
                self._emit('position restored (%s): resuming turn' % (src_l or 'ok'))
            self.last_yaw_mode = 'scaled' if yaw_scale < 0.99 else 'normal'

        # Home moved away while waiting over it (lidar home correction on arrival, or EKF drift): fly back to it
        # at cruise speed instead of creeping at land_xy_speed_ms into 'no pad or map' / a centring timeout.
        # Not below fallback_min_hover_h_m: there an uncentred drone holds (low-altitude rule), never flies about.
        shift_changed = (
            self._acquire_home_shift is not None
            and vec_norm(self._home_shift - self._acquire_home_shift) > 0.05
        )
        # Not while the turn has the sheet in view: it steers to the sheet, this rule back to home, to and fro for minutes (2026-12-24).
        pad = self._pad_goal(fix)
        if (self.phase == 'acquire' and not self._t3_desc and self.lock is None
                and not self._pos_blind_active and not (self._srch_yaw is not None and pad is not None)
                and (distance > cfg['home_reshift_m']
                     or (shift_changed and distance > cfg['clear_home_max_err_m']))
                and h >= cfg['fallback_min_hover_h_m']):
            self._emit('home %.2f m away while over it: flying back to it' % distance)
            self.phase = 'return'
            self.arrival = None
            self._spot_clear_since = None
            self._spot_clear_n = 0
            self.fallback = False
            self._ekf_home_fallback = False
            self._fallback_start_t = None
            self._landing_tier = None
            self._best_goal_dist = None
            self._last_progress_t = t
            self._detour_wps = []
            self._last_plan_t = -1e9

        # Transit phases: face, retrace, return, detour.
        eff_standoff = cfg['standoff_m']
        is_narrow_corr = False
        if self.phase in ('face', 'retrace', 'return', 'detour'):
            standoff = cfg['standoff_m']
            eff_standoff, is_narrow_corr = _effective_corridor_standoff(
                dirs, bins_arr, clear, standoff, cfg['min_standoff_m'])
            self.last_corridor_mode = 'narrow' if is_narrow_corr else 'open'
            # Home blocked (see RTH_DEFAULTS home_blocked_*): navigate to a free waiting point near home instead.
            self._map.drop_shadows_near(goal_pos, standoff + cfg['plan_margin_m'] + 0.20)
            if vec_norm(goal_pos - cur) > cfg['home_blocked_judge_m'] and not self._home_blk_active:
                self._map.drop_near(goal_pos, cfg['min_standoff_m'] + cfg['home_blocked_exit_margin_m'])
            # Blocked = a real measured return inside min_standoff_m of home.
            home_clr = self._map.clearance_at(goal_pos, self._map._hit_centres(real_only=True))
            blk_r = cfg['min_standoff_m'] + (cfg['home_blocked_exit_margin_m'] if self._home_blk_active else 0.0)
            if home_clr < blk_r:
                if self._home_blk_since is None or t < self._home_blk_since:
                    self._home_blk_since = t
            else:
                self._home_blk_since = None
            if (home_clr < blk_r and (self._home_blk_active
                                      or t - self._home_blk_since >= cfg['home_blocked_enter_s'])):
                need = standoff + 0.05
                wp = self._home_wait_pt
                if wp is None or self._map.clearance_at(wp) < need:
                    if cfg['async_plan']:
                        worker = _plan_worker()
                        got_w = worker.take_wait_spot(self._plan_owner)
                        wp_found = None
                        wp_ready = False
                        if got_w is not None:
                            _wseq, pg, pc, pwp, _werr = got_w
                            if (_wseq == self._wait_spot_seq and vec_norm(pg - goal_pos) <= 0.60
                                    and vec_norm(pc - cur) <= 1.00):
                                wp_found = pwp
                                wp_ready = True
                        if wp_ready:
                            if wp_found is None:
                                return self.stop('home blocked: obstacle %.2f m from home, no free spot within %.1f m'
                                                 % (home_clr, cfg['home_blocked_r_max_m']))
                            wp = wp_found
                        else:
                            if not worker.busy_wait_spot(self._plan_owner):
                                self._wait_spot_seq += 1
                                worker.submit_wait_spot(
                                    self._plan_owner, self._wait_spot_seq, self._map,
                                    goal_pos, cur, need, cfg['min_standoff_m'], cfg['home_blocked_r_max_m'])
                            v[2] = float(np.clip(h - self.target_height,
                                                 -cfg['climb_speed_ms'], cfg['climb_speed_ms']))
                            v, _, _ = self._apply_safety_shield(
                                v, dirs, bins_arr, clear, eff_standoff,
                                yaw=yaw, cur=cur,
                                dynamic_obs=self._dyn_obs_now, mask_bins=self._dyn_bin_mask)
                            self._prev_vxy = v[:2].copy()
                            return v
                    else:
                        wp = self._map.nearest_reachable_free_point(
                            goal_pos, cur, need, cfg['min_standoff_m'], cfg['home_blocked_r_max_m'])
                        if wp is None:
                            return self.stop('home blocked: obstacle %.2f m from home, no free spot within %.1f m'
                                             % (home_clr, cfg['home_blocked_r_max_m']))
                    self._home_wait_pt = wp
                    self._home_wait_t = None
                    self._home_wp_best = None
                    self._detour_wps = []
                    self._last_plan_t = -1e9
                if not self._home_blk_active:
                    self._home_blk_active = True
                    self._best_goal_dist = None
                    self._last_progress_t = t
                    self._emit('home blocked: obstacle %.2f m from home (< %.2f m), waiting %.2f m from home'
                               % (home_clr, cfg['min_standoff_m'], vec_norm(wp - goal_pos)))
                wait_dist = vec_norm(wp - goal_pos)
                home_pos = goal_pos
                goal_pos = wp
                goal_vec = wp - cur
                distance = vec_norm(goal_vec)
                if self._home_wp_best is None or distance < self._home_wp_best - 0.10 or t < self._home_wp_t:
                    self._home_wp_best = distance
                    self._home_wp_t = t
                elif distance >= 0.25 and t - self._home_wp_t >= cfg['home_blocked_stuck_s']:
                    return self.stop('home blocked: obstacle %.2f m from home, no way to a free spot near it; '
                                     'holding %.2f m from home'
                                     % (home_clr, vec_norm(cur - home_pos)))
                if distance < 0.25:
                    # Face home while waiting: only the forward depth cone can erase depth-seen cells (a person
                    # who walked away), and the wait only counts once home is in view. Freeze yaw if blind.
                    hv = home_pos - cur
                    yerr = wrap(math.atan2(hv[1], hv[0]) - yaw) if vec_norm(hv) > 0.2 else 0.0
                    if pos_blind:
                        v[3] = 0.0
                    else:
                        v[3] = float(np.clip(1.2 * yerr, -eff_yaw_max, eff_yaw_max))
                    if abs(yerr) > 0.35 or pos_blind:
                        self._home_wait_t = None
                    elif self._home_wait_t is None or t < self._home_wait_t:
                        self._home_wait_t = t
                    if self._home_wait_t is not None and t - self._home_wait_t >= cfg['home_blocked_wait_s']:
                        return self.stop('home blocked: obstacle %.2f m from home, holding %.2f m from home'
                                         % (home_clr, wait_dist))
                    self._last_progress_t = t
                    v[:2] = np.zeros(2, dtype=np.float64) if (pos_blind and src_l == 'none') else limit(
                        goal_vec * 0.8, cfg['land_xy_speed_ms'])
                    v[2] = float(np.clip(h - self.target_height, -cfg['climb_speed_ms'], cfg['climb_speed_ms']))
                    v, _, _ = self._apply_safety_shield(
                        v, dirs, bins_arr, clear, eff_standoff,
                        yaw=yaw, cur=cur,
                        dynamic_obs=self._dyn_obs_now, mask_bins=self._dyn_bin_mask)
                    self._prev_vxy = v[:2].copy()
                    return v
            elif self._home_blk_active:
                self._home_blk_active = False
                self._home_wait_pt = None
                self._home_wp_best = None
                self._home_wait_t = None
                self._best_goal_dist = None
                self._last_progress_t = t
                self._detour_wps = []
                self._last_plan_t = -1e9
                self._emit('home clear again (nearest obstacle %.2f m), resuming' % home_clr)
            # After a climb-over, stay elevated until horizontally over home so we never
            # stop and descend back into/onto the barrier we just climbed over!
            if self.target_height > self.height and distance < max(cfg['home_reach_m'], 0.25):
                self.target_height = self.height
            v[2] = float(np.clip(h - self.target_height,
                                 -cfg['climb_speed_ms'], cfg['climb_speed_ms']))

            near_stuck = (not self._home_blk_active and distance < cfg['home_near_m']
                          and self._last_progress_t is not None
                          and t - self._last_progress_t > cfg['home_near_settle_s'])
            if (distance < cfg['home_reach_m'] or near_stuck) and abs(h - self.height) < cfg['height_reach_m']:
                if near_stuck:
                    self._emit('arrived %.2f m from home (obstacle keeps it from closer)' % distance)
                self._detour_wps = []
                self._turn_dir = 0
                if self._pad_available and not cfg['pad_skip_align_without_lock']:
                    self.phase = 'align'
                    self._align_start_t = t
                else:
                    if not self._pad_available:
                        self._emit('over home (%.2f m), no pad camera: checking the spot and landing' % distance)
                    else:
                        self._emit('over home (%.2f m), checking for pad before fallback land' % distance)
                    self.phase = 'acquire'
                    self.arrival = t
                    self._acquire_home_shift = self._home_shift.copy()
                    self._align_start_t = None
                    self._turn_target = None
                    self._prev_vxy = np.zeros(2, dtype=np.float64)
                    return np.zeros(4, dtype=np.float64)
            else:
                # Track progress for stagnation / dead-end detection (ignore initial in-place face turn).
                left = self._way_left(cur, distance)
                if self.phase == 'face' or self._best_goal_dist is None or left < self._best_goal_dist - 0.15:
                    if self._best_goal_dist is None or left < self._best_goal_dist:
                        self._best_goal_dist = left
                    self._last_progress_t = t
                elif t - self._last_progress_t > cfg['stagnation_timeout_s']:
                    return self._handle_dead_end(
                        t, h, overhead, 'route blocked (stagnation / dead end)')

                # Standing in front of a blocked breadcrumb: the plan "beside it" ends 0.2 m away and counts as a way, so the way round
                # was never looked for and RTH gave up (person standing in a 2.2 m gap, simulated 2026-12-23: 0 of 20 came home).
                # Aim at a breadcrumb further along; the planner then goes round, if there is a way it knows.
                # Only while it stands still: 8 s without moving 0.5 m or turning 15 deg (looking around in a dead end is standing still).
                if (self._still is None or t < self._still[0] or vec_norm(cur - self._still[1]) > 0.5
                        or (self._dead_end_t is None and abs(wrap(yaw - self._still[2])) > math.radians(15.0))):
                    self._still = (t, cur.copy(), yaw)
                if (self._rel_crumbs and self._crumb_idx > 0 and not self._home_blk_active
                        and t - self._still[0] > cfg['crumb_skip_after_s']):
                    k, way_c = self._crumb_idx, self._crumb_way
                    if self._skip_from is None or self._skip_from - way_c[k] > cfg['crumb_skip_max_m'] + 3.0:
                        self._skip_from = float(way_c[k])
                    while k > 0 and way_c[self._crumb_idx] - way_c[k] < cfg['crumb_skip_m']:
                        k -= 1
                    # Home itself is near and the breadcrumbs lead a long way round to it: aim at home, not back at the route.
                    if distance <= cfg['plan_horizon_m'] - 1.0 and distance < 0.7 * way_c[self._crumb_idx]:
                        k = 0
                    if k == 0 or self._skip_from - way_c[k] <= cfg['crumb_skip_max_m']:
                        self._emit('breadcrumb blocked for %.0f s, aiming %.1f m further along'
                                   % (t - self._still[0], way_c[self._crumb_idx] - way_c[k]))
                        self._still = None
                        self._crumb_idx = k
                        self._last_progress_t = t
                        self._best_goal_dist = None
                        self._detour_wps = []
                        self._last_plan_t = -1e9
                        self._dead_end_t = None

                # Determine current high-level target (breadcrumb or home).
                crumb_wp = None
                if self._rel_crumbs and self._crumb_idx >= 0:
                    crumb_wp = self._select_breadcrumb_target(
                        cur, goal_pos, dirs, bins_arr, clear, standoff)
                nav_target = crumb_wp if crumb_wp is not None else goal_pos
                direct_vec = nav_target - cur
                direct_dist = vec_norm(direct_vec)

                # Check whether the direct swept corridor to nav_target is clear
                # in BOTH live bins and the persistent obstacle map.
                # In narrow corridors (2.10-2.38 m), use opposing-wall eff_standoff and
                # min_standoff_m-quantization-safe map check so we fly straight down the
                # center without 20 Hz replan storms.
                chk_standoff = eff_standoff
                map_standoff = (min(eff_standoff, cfg['min_standoff_m']) - 0.12
                                if is_narrow_corr else standoff)
                direct_clear = True
                direct_unk = False
                if direct_dist > 0.10:
                    u_dir = direct_vec / direct_dist
                    # Require modest clearance hysteresis when exiting 'detour' back to direct
                    # retrace/return so 5-deg lidar bin quantization cannot 20 Hz chatter.
                    exit_hyst = 0.20 if (self.phase == 'detour' and direct_dist > 0.80 and not is_narrow_corr) else 0.0
                    s_dir, direct_unk = corridor_clearance(dirs, bins_arr, clear, u_dir, chk_standoff)
                    if direct_unk:
                        direct_clear = False
                    elif s_dir < min(direct_dist - 0.05, 2.8) + exit_hyst:
                        direct_clear = False
                    elif not self._map.segment_clear(
                        cur, nav_target,
                        map_standoff + (0.05 if exit_hyst > 0.0 else (-0.05 if not is_narrow_corr else 0.0)),
                        max_dist=min(direct_dist, 3.2),
                    ):
                        direct_clear = False

                # Decide between direct return/retrace and A* detour.
                if direct_unk:
                    # Unknown forward sector: freeze forward motion and wait.
                    self._detour_wps = []
                    self._wait_unknown(t)
                    step_target = nav_target
                elif direct_clear:
                    self._dead_end_t = None
                    self._detour_wps = []
                    step_target = nav_target
                    if self.phase == 'detour':
                        self.phase = 'retrace' if (crumb_wp is not None and self._crumb_idx > 0) else 'return'
                else:
                    # Obstacle blocks direct corridor -> plan A* detour!
                    # Drop reached detour waypoints.
                    while (self._detour_wps
                           and vec_norm(self._detour_wps[0] - cur) < cfg['detour_reach_m']):
                        self._detour_wps.pop(0)
                    # Near a waypoint with the one after it in the clear: round the corner instead of flying up to it.
                    if cfg['fly_while_turning'] and len(self._detour_wps) > 1:
                        d2 = self._detour_wps[1] - cur
                        n2 = vec_norm(d2)
                        if vec_norm(self._detour_wps[0] - cur) < 0.80 and n2 > 0.10:
                            s2, unk2 = corridor_clearance(dirs, bins_arr, clear, d2 / n2, eff_standoff)
                            if (not unk2 and s2 >= min(n2 - 0.05, 2.8)
                                    and self._map.segment_clear(cur, self._detour_wps[1], eff_standoff, max_dist=n2)):
                                self._detour_wps.pop(0)

                    # Align leg_blocked with min_standoff_m / eff_standoff (and debounce transient
                    # grid-quantization flickers) so 2.20-2.38 m corridors never 20 Hz replan-storm.
                    leg_standoff = min(eff_standoff, cfg['min_standoff_m'])
                    leg_map_r = leg_standoff - (0.12 if is_narrow_corr else 0.06)
                    leg_blocked = not self._detour_wps
                    if self._detour_wps:
                        d_wp = self._detour_wps[0] - cur
                        dw_n = vec_norm(d_wp)
                        if dw_n > 0.10:
                            sw, sw_unk = corridor_clearance(dirs, bins_arr, clear, d_wp / dw_n, leg_standoff)
                            map_blk = not self._map.segment_clear(cur, self._detour_wps[0], leg_map_r, max_dist=dw_n)
                            if sw_unk or sw < min(dw_n - 0.05, 0.25):
                                leg_blocked = True
                            elif (sw < min(dw_n - 0.05, 0.35) or map_blk) and (t - self._last_plan_t >= 0.15):
                                leg_blocked = True

                    periodic = (t - self._last_plan_t >= cfg['replan_period_s'])
                    plan_stalled = False
                    # Plan with grid-quantization margin (+0.16 m) so waypoints stay
                    # strictly outside the 20 Hz reactive safety shield.
                    plan_tgt = goal_pos if crumb_wp is None else nav_target
                    # Where it may climb over, that comes before a long way round through ground nobody has seen
                    if self._wide_t is not None and distance < self._wide_d - 1.0:
                        self._wide_t = None
                    wide_over = self._wide_t is not None and t - self._wide_t > cfg['wide_look_s']
                    no_wide = {'wide_pad_m': 0} if wide_over or (overhead and h + 0.15 < cfg['max_climb_over_h_m']) else {}
                    result = None
                    if cfg['async_plan']:
                        worker = _plan_worker()
                        got = worker.take(self._plan_owner)
                        if got is not None:
                            _seq, p_cur, p_tgt, p_wps, p_status = got
                            if (_seq == self._plan_seq and vec_norm(p_cur - cur) <= cfg['plan_accept_m']
                                    and vec_norm(p_tgt - plan_tgt) <= 0.30):
                                result = (p_wps, p_status)
                        if (leg_blocked or periodic) and not worker.busy(self._plan_owner):
                            self._last_plan_t = t
                            self._plan_seq += 1
                            worker.submit(self._plan_owner, self._plan_seq, self._map, cur, plan_tgt, goal_pos,
                                          crumb_wp is not None, dict(cfg, crumb_side_m=self._crumb_side, **no_wide))
                        if result is None and leg_blocked:
                            # Waiting for the background planner: hover (never fly a blocked leg).
                            self._detour_wps = []
                            plan_stalled = True
                    elif leg_blocked or periodic:
                        self._last_plan_t = t
                        result = plan_with_fallbacks(self._map, cur, plan_tgt, goal_pos, crumb_wp is not None, dict(cfg, crumb_side_m=self._crumb_side, **no_wide))
                    if result is not None:
                        wps, status = result
                        if status != 'ok' or not wps:
                            # Debounce transient 1-frame noise/drift replan misses by
                            # block_hold_s (2.0 s) before declaring a true dead end.
                            if self._dead_end_t is None:
                                self._dead_end_t = t
                            waited = t - self._dead_end_t
                            if waited >= cfg['block_hold_s'] and (
                                    waited >= (min(5.0, cfg['dead_end_patience_s']) if wide_over else cfg['dead_end_patience_s'])
                                    or (overhead and h + 0.15 < cfg['max_climb_over_h_m'])):
                                return self._handle_dead_end(
                                    t, h, overhead, 'route blocked (no clear detour)')
                            if leg_blocked:
                                self._detour_wps = []
                                plan_stalled = True
                        else:
                            self._dead_end_t = None
                            if self._wide_t is None and _beyond(wps, (cur, plan_tgt, goal_pos), 4.0):
                                self._wide_t, self._wide_d = t, distance
                            # Hysteresis: on a periodic refresh while current leg is still clear,
                            # do not flip to the opposite side of a symmetric obstacle.
                            if leg_blocked and self._turns_back(t, cur, wps, plan_tgt):
                                self._detour_wps = []
                                plan_stalled = True
                            elif leg_blocked or not self._detour_wps or _swap_plan(cur, self._detour_wps, wps, plan_tgt):
                                self._detour_wps = wps
                                self._note_plan(cur, wps, plan_tgt)
                            if self.phase != 'detour':
                                self.phase = 'detour'
                                if not self._detour_announced:
                                    self._emit('obstacle detour active')
                                    self._detour_announced = True

                    step_target = (cur if (plan_stalled or not self._detour_wps)
                                   else self._detour_wps[0])

                coasting = False
                if self.phase == 'detour' or not direct_clear:
                    waiting = vec_norm(step_target - cur) <= 0.05 and not direct_unk
                    if not waiting:
                        self._stall_t = None
                    elif self._stall_t is None or t < self._stall_t:
                        self._stall_t = t
                    vn = vec_norm(self._prev_vxy)
                    if (waiting and cfg['fly_while_turning'] and self._dead_end_t is None and not pos_blind
                            and t - self._stall_t <= cfg['plan_coast_s'] and vn > 0.10):
                        # The planner needs 0.1-0.3 s: braking to zero each time made RTH jerk. Go on as long as the lidar sees
                        # 0.6 m of clear way; the shield below still has the last word.
                        s_c, unk_c = corridor_clearance(dirs, bins_arr, clear, self._prev_vxy / vn, eff_standoff)
                        if not unk_c and s_c >= 0.60:
                            coasting = True
                else:
                    self._stall_t = None
                step_vec = step_target - cur
                step_dist = vec_norm(step_vec)
                if coasting:
                    v[:2] = limit(self._prev_vxy, cfg['plan_coast_ms'])
                if (step_dist <= 0.05 and not pos_blind and self._dead_end_t is not None
                        and t - self._dead_end_t >= cfg['block_hold_s']):
                    # Look around: only the depth camera may clear marks of low things, and it sees 35 deg to each side.
                    side = 1.0 if int((t - self._dead_end_t - cfg['block_hold_s']) / 6.0) % 2 == 0 else -1.0
                    to_tgt = nav_target - cur
                    err = wrap(math.atan2(to_tgt[1], to_tgt[0]) + side * math.radians(50.0) - yaw)
                    lim = min(math.radians(20.0), float(eff_yaw_max))
                    v[3] = max(-lim, min(lim, 1.6 * err))
                if step_dist > 0.05:
                    # Near verified-clear home: with a locked pad (<= 0.75 m), creep gently onto
                    # home while pre-aligning to landing heading; without a locked pad
                    # (<= near_home_hold_yaw_m = 1.0 m), hold current yaw (v[3] = 0.0) and slide
                    # at <= near_home_speed_ms (0.30 m/s). Still protected by direct_clear,
                    # persistent depth memory, and the 20 Hz swept-corridor safety shield.
                    at_home_target = (crumb_wp is None or self._crumb_idx == 0)
                    if self._pad_available and self.last_pad_locked:
                        near_home_creep = (
                            self.phase in ('return', 'retrace') and at_home_target
                            and direct_clear and not direct_unk and distance <= 0.75
                        )
                    else:
                        near_home_creep = (
                            self.phase in ('face', 'return', 'retrace') and at_home_target
                            and direct_clear and not direct_unk
                            and distance <= cfg['near_home_hold_yaw_m']
                        )
                    if near_home_creep:
                        err_h = wrap(self.heading - yaw)
                        if not (self._pad_available and self.last_pad_locked):
                            v[3] = 0.0
                            if abs(v[2]) < 0.08 and not (pos_blind and src_l == 'none'):
                                if self.phase == 'face':
                                    self.phase = ('retrace' if (crumb_wp is not None and self._crumb_idx > 0)
                                                  else 'return')
                                v[:2] = limit(step_vec * 0.90, cfg['near_home_speed_ms'])
                        else:
                            if pos_blind:
                                v[3] = 0.0
                            else:
                                v[3] = self._yaw_cmd_with_hysteresis(
                                    err_h, eff_yaw_max, target_mode='home_heading',
                                    yaw=yaw, ir_tex=ir_tex, now_t=t)
                            if abs(v[2]) < 0.08 and not (pos_blind and src_l == 'none'):
                                v[:2] = limit(step_vec * 0.90, 0.24)
                    else:
                        travel_bearing = math.atan2(step_vec[1], step_vec[0])
                        wanted = travel_bearing
                        if cfg['fly_while_turning']:
                            # Slow down for the end of the way, not for every waypoint on it.
                            way = [step_target]
                            if self.phase == 'detour' and self._detour_wps:
                                way = list(self._detour_wps)
                            left = _way_m(cur, way)
                            if crumb_wp is not None and self._crumb_idx > 0:
                                left += float(self._crumb_way[self._crumb_idx])
                            if left > step_dist > 0.05:
                                step_vec = step_vec * (left / step_dist)
                            la = point_along(cur, way, cfg['yaw_lookahead_m']) - cur
                            if vec_norm(la) > 0.40:
                                wanted = math.atan2(la[1], la[0])
                            elif (len(way) == 1 and step_dist < 0.40
                                    and abs(wrap(travel_bearing - yaw)) < cfg['face_yaw_tol_rad']):
                                # A bearing to a point this close is noise. Only with the nose already on it: 19 deg off, RTH neither
                                # turned nor flew (too much for the yaw gate, too little for on_seen) until the stagnation hold.
                                wanted = yaw
                        # L3: bounded info-gain yaw bias (+-20 deg) clamped strictly within +-35 deg
                        # of travel_bearing so the D430 depth cone still covers the swept corridor.
                        if (self._last_ap.get('tex_fresh', False)
                                and cfg['info_bias_enabled']
                                and not pos_blind and not vio_marginal
                                and self.phase in ('return', 'retrace', 'detour')
                                and step_dist > 0.80):
                            wanted, bias_rad = self._active_yaw.apply_info_bias(
                                travel_bearing, self._last_ap.get('ir_tex'))
                            wanted = self._active_yaw.clamp_to_safe_cone(travel_bearing, wanted)
                            self.last_yaw_bias_deg = math.degrees(bias_rad)
                        err = wrap(wanted - yaw)
                        err_travel = wrap(travel_bearing - yaw)
                        known_bins = (bins_arr != UNKNOWN_CM)
                        min_obs = float(np.min(clear[known_bins])) if np.any(known_bins) else 0.0
                        retrace_relaxed = (
                            self.phase == 'retrace' and direct_clear and not direct_unk and min_obs >= 2.5
                        )
                        yaw_gate = (
                            cfg['face_yaw_tol_rad'] if self.phase == 'face'
                            else (cfg['retrace_yaw_tol_rad'] if retrace_relaxed else cfg['move_yaw_tol_rad'])
                        )
                        base_spd = (cfg['detour_speed_ms'] if self.phase == 'detour'
                                    else (cfg['retrace_speed_ms'] if self.phase == 'retrace'
                                          else cfg['cruise_speed_ms']))
                        # L2: proactive speed cap on low-texture scenes (tex < 22)
                        base_spd *= float(self._last_ap.get('speed_scale', 1.0))
                        if src_l == 'lidar_odom':
                            base_spd = min(base_spd, 0.38)
                        if self._vel_aided:
                            base_spd = min(base_spd, cfg['vel_aided_speed_ms'])
                        # L2: refine eff_yaw_max using actual turn direction R_turn = R (CW) / L (CCW)
                        if not pos_blind and self._last_ap.get('tex_fresh', False):
                            turn_hint = self._turn_dir if self._turn_dir != 0 else (1.0 if err >= 0.0 else -1.0)
                            ap_dir = self._active_yaw.evaluate(
                                pos_source=pos_source, vio_quality=vio_quality, n_feat=n_feat,
                                ir_tex=ir_tex, now_t=t, yaw=None, yaw_rate_hint=turn_hint,
                                perception_aware=bool(cfg['perception_aware_yaw']),
                                freeze_on_loss=bool(cfg['freeze_yaw_on_pos_loss']),
                            )
                            eff_yaw_max = cfg['yaw_rate_max_rads'] * float(ap_dir['yaw_scale'])
                            self.last_yaw_scale = float(ap_dir['yaw_scale'])
                        if pos_blind:
                            # L4 / Handover #2: zero yaw slew while blind (holdover/none/land).
                            v[3] = 0.0
                            if (self.phase != 'face' and src_l == 'holdover'
                                    and abs(err_travel) < cfg['move_yaw_tol_rad']
                                    and abs(v[2]) < 0.08 and not direct_unk):
                                spd = min(base_spd, 0.30) * max(0.35, math.cos(err_travel))
                                v[:2] = limit(step_vec * 0.90, spd)
                        elif (vio_marginal and self.phase in ('face', 'return', 'retrace')
                              and direct_clear and not direct_unk
                              and abs(err_travel) <= cfg['crab_max_yaw_err_rad']
                              and abs(v[2]) < 0.08):
                            # Perception-aware crabbing (PAMPC / RAPTOR): travel vector stays inside the
                            # +-38 deg (< +-44 deg) D430 forward depth cone so low obstacles are still seen,
                            # while zero yaw slew preserves marginal VIO tracks.
                            v[3] = 0.0
                            self.last_yaw_mode = 'crabbing'
                            if not self._crab_announced:
                                self._crab_announced = True
                                self._emit('perception-aware crabbing (q=%s, feat=%s): holding yaw'
                                           % (str(vio_quality), str(n_feat)))
                            if self.phase == 'face':
                                self.phase = ('retrace' if (crumb_wp is not None and self._crumb_idx > 0)
                                              else 'return')
                            crab_cap = (cfg['crab_speed_ms'] if min_obs >= 2.0
                                        else min(cfg['crab_speed_ms'], 0.40))
                            spd = min(base_spd, crab_cap) * max(0.55, math.cos(err_travel))
                            v[:2] = limit(step_vec * 0.90, spd)
                        else:
                            v[3] = self._yaw_cmd_with_hysteresis(
                                err, eff_yaw_max, target_mode='transit',
                                yaw=yaw, ir_tex=ir_tex, now_t=t)
                            # Turn to face travel direction so forward D430 depth cone leads motion.
                            # Over ground the camera has seen this flight, fly now and turn on the way (SeenGround).
                            on_seen = (cfg['fly_while_turning'] and not direct_unk and self._seen_pos is not None
                                       and abs(err_travel) >= math.radians(20.0)
                                       and self._seen.clear_ahead(
                                           t, self._seen_pos, (math.cos(travel_bearing), math.sin(travel_bearing)),
                                           min(cfg['seen_look_m'], step_dist), h))
                            if (abs(err_travel) < yaw_gate or on_seen) and abs(v[2]) < 0.08 and not direct_unk:
                                if self.phase == 'face':
                                    self.phase = ('retrace' if (crumb_wp is not None and self._crumb_idx > 0)
                                                  else 'return')
                                # Gently taper speed during mild heading adjustments.
                                spd = base_spd * max(0.35, math.cos(err_travel))
                                if on_seen:
                                    spd = max(spd, min(base_spd, cfg['fly_turn_speed_ms']))
                                if self.phase == 'detour' and cfg['dwa_glide_enabled']:
                                    v[:2] = self._dwa_local_glide(
                                        step_vec, spd, dirs, bins_arr, clear, eff_standoff)
                                else:
                                    v[:2] = limit(step_vec * 0.90, spd)

        # Heading alignment over home before pad acquisition. Hold XY gently onto
        # goal_vec (360-deg lidar-map home when available) so flow bias during the
        # ~12 s 180-deg turn cannot walk the vehicle off-pad toward nearby obstacles.
        if self.phase == 'align':
            if self._align_start_t is None or t < self._align_start_t:
                self._align_start_t = t
            if (t - self._align_start_t) > cfg['align_timeout_s']:
                return self.stop('align timeout')
            if bool(np.all((bins_arr != UNKNOWN_CM) & (clear >= cfg['standoff_m']))):
                if self._spot_clear_since is None or t < self._spot_clear_since:
                    self._spot_clear_since = t
                    self._spot_clear_n = 1
                else:
                    self._spot_clear_n += 1
            else:
                self._spot_clear_since = None
                self._spot_clear_n = 0
            v[:2] = np.zeros(2, dtype=np.float64) if (pos_blind and src_l == 'none') else limit(
                goal_vec * 0.8, cfg['land_xy_speed_ms'])
            v[2] = float(np.clip(h - self.height, -cfg['climb_speed_ms'], cfg['climb_speed_ms']))
            err = wrap(self.heading - yaw)
            if pos_blind:
                v[3] = 0.0
            else:
                v[3] = self._yaw_cmd_with_hysteresis(
                    err, eff_yaw_max, target_mode='home_heading',
                    yaw=yaw, ir_tex=ir_tex, now_t=t)
            if abs(err) < cfg['align_yaw_tol_rad'] and abs(h - self.height) < cfg['height_reach_m']:
                self.phase = 'acquire'
                self.arrival = t
                self._acquire_home_shift = self._home_shift.copy()
                self._align_start_t = None
                self._turn_dir = 0
                self._turn_target = None

        # Precision landing acquisition and descent (3-tier policy):
        #   Tier 1 (Pad locked): precision visual descent to land_handoff_h_m (0.30 m) -> AUTO_LAND.
        #   Tier 2 (Lidar-map fallback): center at >= 0.60 m (safe optical-flow height),
        #     commit straight to continuous AUTO_LAND at fallback_land_handoff_h_m (0.60 m)
        #     without ever lingering/hovering below fallback_min_hover_h_m (0.55 m).
        #   Tier 3 (No pad & no map, clear spot): if allow_clear_home_land, all 72 bins
        #     (including remembered depth-only cells) known & >= standoff_m for >= spot_verify_s,
        #     h >= 0.50 m, and |home_vec| <= 0.35 m (home_reshift_m) -> center at >= 0.55 m and
        #     descend/commit straight to continuous AUTO_LAND on EKF home once <= 0.30 m (clear_home_max_err_m).
        if self.phase in ('acquire', 'descend'):
            all_clear, spot_near = self._spot_clear(t, cur, yaw, bins_arr, clear, np.asarray(bins, dtype=np.int64))
            if (not all_clear and self.phase == 'acquire' and self._srch_yaw is not None and self.lock is None and not self.fallback
                    and self._srch_rad < math.radians(2.0 * cfg['pad_search_turn_deg']) and self._search_time_left(t)
                    and h >= cfg['fallback_min_hover_h_m']):
                # The turn passes headings with an unknown or close sector. No descent there: go on turning, over the sheet once it is seen.
                self._spot_clear_since = None
                self._spot_clear_n = 0
                return self._search_turn(t, v, yaw, pad if pad is not None else home_vec, dirs, bins_arr, clear)
            if not all_clear:
                self._spot_clear_since = None
                self._spot_clear_n = 0
                if (self._t3_desc and self._ekf_home_fallback
                        and vec_norm(home_vec) <= cfg['clear_home_max_err_m']):
                    # Spot was checked clear from cruise height and the descent is under way: a return
                    # appearing now (floor, a person stepping in) is not a reason to hover low. Land.
                    self._emit('clearance changed during the descent at %.2f m: landing' % h)
                    self.phase = 'land'
                    self._prev_vxy = np.zeros(2, dtype=np.float64)
                    return np.zeros(4, dtype=np.float64)
                return self._wait_spot(t, h, spot_near)
            self._spot_wait_last = self._spot_blk_t = None
            if self._spot_clear_since is None or t < self._spot_clear_since:
                self._spot_clear_since = t
                self._spot_clear_n = 1
            else:
                self._spot_clear_n += 1

            mapped_vec = None
            if mapped is not None:
                mv = np.asarray(mapped, dtype=np.float64)[:2]
                if np.isfinite(mv).all() and vec_norm(mv) <= cfg['map_max_offset_m']:
                    mapped_vec = mv

            if not self.fallback and pad is not None:
                land_goal = pad
                self.lost = None
                self._landing_tier = 'pad'
                if self.lock is None:
                    self.lock = t
            elif self.lock is not None:
                # Losing an established pad lock freezes descent immediately; never
                # silently downgrade to map/EKF landing after losing an active pad lock,
                # and never let acquire_timeout_s delay pad_lost_timeout_s.
                if self.lost is None:
                    self.lost = t
                if (t - self.lost) > cfg['pad_lost_timeout_s']:
                    return self.stop('pad lost')
                self._prev_vxy = np.zeros(2, dtype=np.float64)
                return v
            elif (self.phase == 'acquire' and self._pad_available
                  and (t - self.arrival) < cfg['acquire_timeout_s']
                  and h >= cfg['fallback_min_hover_h_m']):
                # Hold XY gently onto home/mapped at safe optical-flow height (>= 0.55 m)
                # during the acquire window so drift cannot walk > 0.30 m off home.
                hold_vec = mapped_vec if mapped_vec is not None else home_vec
                v[:2] = limit(hold_vec * 0.8, cfg['land_xy_speed_ms'])
                v[2] = 0.0
                v, _, _ = self._apply_safety_shield(v, dirs, bins_arr, clear, cfg['standoff_m'])
                self._prev_vxy = v[:2].copy()
                return v
            elif (self.phase == 'acquire' and self._pad_available
                  and (t - self.arrival) < cfg['acquire_timeout_s']
                  and h < cfg['clear_home_min_h_m']):
                # Never hover/linger below 0.50 m optical-flow floor waiting for a missing pad.
                return self.stop('altitude too low for no-pad hover')
            elif (self.phase == 'acquire' and self._pad_available and not self.fallback
                  and self._pos_err_m > cfg['pad_search_err_m'] and h >= cfg['fallback_min_hover_h_m']
                  and self._srch_rad < math.radians(cfg['pad_search_turn_deg']) and self._search_time_left(t)):
                return self._search_turn(t, v, yaw, mapped_vec if mapped_vec is not None else home_vec, dirs, bins_arr, clear)
            elif mapped_vec is not None and not self._ekf_home_fallback:
                # Tier 2: Takeoff lidar-map fallback (no low-altitude hover < 0.55 m).
                self.map_lost = None
                if not self.fallback:
                    self._emit('No pad lock. Landing at lidar-map home.')
                if self._fallback_start_t is None or t < self._fallback_start_t:
                    self._fallback_start_t = t
                self.fallback = True
                self._landing_tier = 'map'
                land_goal = mapped_vec
            else:
                if self.fallback and not self._ekf_home_fallback:
                    # Transient ICP drop during established Tier-2 descent: freeze briefly first.
                    if self.map_lost is None:
                        self.map_lost = t
                    if (t - self.map_lost) <= cfg['map_lost_timeout_s']:
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return v
                home_err = vec_norm(home_vec)
                t3_max_err = max(cfg['clear_home_max_err_m'], cfg['home_reshift_m'])
                in_t3_range = (
                    home_err <= cfg['clear_home_max_err_m']
                    or (h >= cfg['fallback_min_hover_h_m']
                        and (home_err <= t3_max_err or self._t3_desc))
                )
                if (cfg['allow_clear_home_land'] and all_clear
                        and h >= cfg['clear_home_min_h_m']
                        and in_t3_range):
                    # Tier 3: No pad/map, verified clear 360-deg spot near EKF home ->
                    # center at safe height (>= 0.55 m) and commit straight to AUTO_LAND.
                    if not self._ekf_home_fallback:
                        self._emit('No pad/map — landing spot clear, committing AUTO_LAND on EKF home')
                    if self._fallback_start_t is None or t < self._fallback_start_t:
                        self._fallback_start_t = t
                    self.fallback = True
                    self._ekf_home_fallback = True
                    self._landing_tier = 'ekf_clear'
                    land_goal = home_vec
                else:
                    return self.stop('no pad or map')

            v[:2] = limit(land_goal * 0.9, cfg['land_xy_speed_ms'])
            land_err = vec_norm(land_goal)
            spot_ok = self._spot_verified(t)
            fb_timed_out = (self._fallback_start_t is not None
                            and (t - self._fallback_start_t) > cfg['fallback_center_timeout_s'])
            if self._ekf_home_fallback:
                # Tier 3: center at safe height (>= 0.55 m) and commit directly to AUTO_LAND
                # without ever lingering in low hover where optical flow degrades.
                v[2] = 0.0
                if self._map_owed_m > cfg['map_owed_max_m'] and not self._t3_desc and h >= cfg['fallback_min_hover_h_m']:
                    if self._owed_t is None or t < self._owed_t:
                        self._owed_t = t
                        self._emit('map says the position is %.1f m off: waiting over home until that is taken in' % self._map_owed_m)
                    if t - self._owed_t < cfg['map_owed_wait_s']:
                        self._fallback_start_t = t          # centring has its own time after this
                        self._prev_vxy = v[:2].copy()
                        return v
                if (self._home_pending and not self._t3_desc and self.arrival is not None
                        and (t - self.arrival) < cfg['home_anchor_wait_s'] and h >= cfg['fallback_min_hover_h_m']):
                    # Lidar home snapshot still matching: hold over home a moment rather than commit to a descent
                    # (or a direct Auto.Land) that freezes the home correction.
                    self._prev_vxy = v[:2].copy()
                    return v
                if (not self._pad_available and h > cfg['tier3_handoff_h_m'] + 0.05
                        and land_err <= cfg['clear_home_max_err_m'] and spot_ok):
                    # Descend under RTH control (centring on home, checking the spot) to the hand-over height.
                    if not self._t3_desc:
                        self._t3_desc = True
                        self._emit('spot clear, descending %.2f -> %.2f m' % (h, cfg['tier3_handoff_h_m']))
                    v[2] = float(min(cfg['tier3_descend_speed_ms'],
                                     max(0.25, 1.5 * (h - cfg['tier3_handoff_h_m']))))
                    self._prev_vxy = v[:2].copy()
                    return v
                if self._t3_desc and land_err <= cfg['clear_home_max_err_m'] and spot_ok:
                    self.phase = 'land'
                    self._prev_vxy = np.zeros(2, dtype=np.float64)
                    return np.zeros(4, dtype=np.float64)
                if h < cfg['fallback_min_hover_h_m']:
                    if land_err <= cfg['clear_home_max_err_m']:
                        if spot_ok:
                            self.phase = 'land'
                            self._prev_vxy = np.zeros(2, dtype=np.float64)
                            return np.zeros(4, dtype=np.float64)
                    else:
                        return self.stop('low altitude fallback uncentered')
                elif land_err <= cfg['fallback_center_tol_m']:
                    if spot_ok:
                        self.phase = 'land'
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return np.zeros(4, dtype=np.float64)
                elif fb_timed_out:
                    if land_err <= cfg['clear_home_max_err_m'] and spot_ok:
                        self.phase = 'land'
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return np.zeros(4, dtype=np.float64)
                    return self.stop('fallback centering timeout')
            elif self.fallback:
                # Tier 2: lidar-map fallback — center at >= 0.60 m, descend smoothly down to
                # fallback_land_handoff_h_m (0.60 m), and commit directly to AUTO_LAND
                # (never pause/hover below fallback_min_hover_h_m = 0.55 m chasing ICP jitter).
                fb_h = cfg['fallback_land_handoff_h_m']
                fb_min_h = cfg['fallback_min_hover_h_m']
                fb_tol = cfg['fallback_center_tol_m']
                if h <= fb_min_h:
                    if land_err <= cfg['clear_home_max_err_m']:
                        if spot_ok:
                            self.phase = 'land'
                            self._prev_vxy = np.zeros(2, dtype=np.float64)
                            return np.zeros(4, dtype=np.float64)
                        v[2] = 0.0
                    else:
                        return self.stop('low altitude fallback uncentered')
                elif self.phase == 'descend' and h <= fb_h + 0.03 and land_err <= 0.20:
                    if spot_ok:
                        self.phase = 'land'
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return np.zeros(4, dtype=np.float64)
                    v[2] = 0.0
                elif land_err <= fb_tol:
                    if h <= fb_h + 0.03:
                        if spot_ok:
                            self.phase = 'land'
                            self._prev_vxy = np.zeros(2, dtype=np.float64)
                            return np.zeros(4, dtype=np.float64)
                        v[2] = 0.0
                    else:
                        self.phase = 'descend'
                        v[2] = min(cfg['descend_speed_ms'], max(0.08, (h - fb_h) * 1.5))
                elif fb_timed_out:
                    if land_err <= cfg['clear_home_max_err_m'] and spot_ok and h >= cfg['clear_home_min_h_m']:
                        self.phase = 'land'
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return np.zeros(4, dtype=np.float64)
                    return self.stop('fallback centering timeout')
                elif self.phase == 'descend':
                    v[2] = 0.0
            else:
                # Tier 1: precision AprilTag pad descent down to land_handoff_h_m (0.30 m).
                if self.phase == 'descend' and h <= cfg['land_handoff_h_m'] and land_err <= 0.20:
                    self.phase = 'land'
                    self._prev_vxy = np.zeros(2, dtype=np.float64)
                    return np.zeros(4, dtype=np.float64)
                if land_err < cfg['center_tol_m']:
                    self.phase = 'descend'
                    v[2] = cfg['descend_speed_ms']
                    if h <= cfg['land_handoff_h_m']:
                        self.phase = 'land'
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return np.zeros(4, dtype=np.float64)
                elif self.phase == 'descend':
                    # Centered drifted outside tolerance while descending -> freeze vd until re-centered.
                    v[2] = 0.0

        # Apply dynamic ORCA + C3BF safety shield and jerk-continuous velocity filter.
        dt = 0.05 if self._prev_t is None else max(0.01, min(0.25, float(t) - self._prev_t))
        self._prev_t = float(t)
        allow_dyn_evade = (
            bool(self._dyn_obs_now)
            and cfg['use_dynamic_orca']
            and not (pos_blind and src_l == 'none')
            and self.phase in ('face', 'retrace', 'return', 'detour', 'align')
        )
        shield_st = eff_standoff if self.phase in ('face', 'retrace', 'return', 'detour') else cfg['standoff_m']
        sh_bins, sh_clear = bins_arr, clear
        v_n = vec_norm(v[:2])
        if (cfg['side_relief'] and v_n > (0.0 if self.phase == 'align' else 0.05) and not self._dyn_obs_now
                and self.phase in ('face', 'retrace', 'return', 'detour', 'align')):
            sh_bins, sh_clear = _side_relief(dirs, bins_arr, clear, v[:2] / v_n, shield_st, cfg['side_floor_m'])
        # Guard unknown sectors before smoothing, then filter with SmoothVelocityFilter
        # (gentle jerk-limited deceleration slew replaces hard instant zero-snap), then
        # enforce the final CBF-QP + ORCA + Dynamic C3BF shield (always runs last).
        v_raw_xy = v[:2].copy()
        v_sh_pre, s_max, blocked_unk = self._apply_safety_shield(
            v.copy(), dirs, sh_bins, sh_clear, shield_st,
            yaw=yaw, cur=cur,
            dynamic_obs=(self._dyn_obs_now if allow_dyn_evade else None),
            mask_bins=(self._dyn_bin_mask if allow_dyn_evade else None),
            vmax=(cfg['orca_evade_speed_ms'] if allow_dyn_evade else None),
        )
        if blocked_unk:
            v[:2] = 0.0
            self._vel_filt.reset(np.array([0.0, 0.0, float(v[2])], dtype=np.float64))
        elif cfg['use_smooth_vel_filter']:
            dyn_active = bool(allow_dyn_evade and np.linalg.norm(v_sh_pre[:2] - v_raw_xy) > 0.05)
            eff_acc = max(cfg['max_accel_xy_ms2'], 1.45) if dyn_active else cfg['max_accel_xy_ms2']
            eff_jerk = max(cfg['max_jerk_xy_ms3'], 6.0) if dyn_active else cfg['max_jerk_xy_ms3']
            emerg_br = bool(dyn_active or (vec_norm(v_sh_pre[:2]) + 0.12 < vec_norm(self._prev_vxy)))
            # Keep v[3] direct (unfiltered) so instantaneous PAMPC yaw scaling ratios stay exact.
            v_sm, _ = self._vel_filt.step(
                np.array([v_sh_pre[0], v_sh_pre[1], v_sh_pre[2]], dtype=np.float64),
                float(v[3]), dt,
                accel_xy=eff_acc, jerk_xy=eff_jerk,
                emergency_brake=emerg_br, brake_accel=max(cfg['max_accel_xy_ms2'], 1.25),
            )
            v[:2] = v_sm[:2]
            v[2] = v_sh_pre[2]
            # Final safety projection (strictly last; preserves jerk smoothness when already safe).
            v, s_max, blocked_unk = self._apply_safety_shield(
                v, dirs, sh_bins, sh_clear, shield_st,
                yaw=yaw, cur=cur,
                dynamic_obs=(self._dyn_obs_now if allow_dyn_evade else None),
                mask_bins=(self._dyn_bin_mask if allow_dyn_evade else None),
                vmax=(cfg['orca_evade_speed_ms'] if allow_dyn_evade else None),
            )
        else:
            v = v_sh_pre
            if vec_norm(v[:2]) > vec_norm(self._prev_vxy):
                dv = v[:2] - self._prev_vxy
                max_dv = cfg['max_accel_xy_ms2'] * dt
                dv_n = vec_norm(dv)
                if dv_n > max_dv:
                    v[:2] = self._prev_vxy + dv * (max_dv / dv_n)
        self._prev_vxy = v[:2].copy()
        if blocked_unk and self.phase in ('face', 'retrace', 'return', 'detour'):
            self._wait_unknown(t)
        return v

    def _update_home_shift(self, t, shift, pending):
        """Take the lidar home-snapshot EKF error (N, E m) until the Tier 3 descent starts, then freeze it."""
        frozen = self._t3_desc or self.phase in ('descend', 'land', 'hold', 'cancel')
        self._home_pending = bool(pending) and not frozen
        if shift is None or frozen:
            return
        try:
            s = np.array([float(shift[0]), float(shift[1])], dtype=np.float64)
        except (TypeError, ValueError, IndexError):
            return
        if not np.isfinite(s).all() or vec_norm(s) > self.cfg['home_shift_max_m']:
            return
        jump = vec_norm(s - self._home_shift)
        if self._home_shift_locked and jump < self.cfg['home_shift_deadband_m']:
            return
        if jump > 0.05:
            self._emit('home corrected by the lidar pictures: N %+.2f E %+.2f m' % (s[0], s[1]))
        if jump > 0.30:
            # Remembered obstacle cells are in the old (drifted) home frame: drop them, live bins still guard.
            self._map.cells.clear()
            self._last_plan_t = -1e9
        self._home_shift = s
        self._home_shift_locked = True

    def step_exec(self, obs):
        """Shared Offboard Executive adapter matching contract #8.

        obs keys: t, pos_ned, yaw, h, bins, home (HomeRecord), mapped, fix,
                  fresh, bins_fresh, h_valid, pilot_override, overhead_clear,
                  breadcrumbs (optional), ir_tex (optional), dynamic_obs (optional).
        """
        home_rec = obs.get('home')
        pos_ned = obs.get('pos_ned')
        t = float(obs['t'])
        yaw = float(obs['yaw'])
        h = float(obs['h'])
        bins = obs.get('bins')
        fresh = bool(obs.get('fresh', True)) and bool(obs.get('bins_fresh', True)) and bool(obs.get('h_valid', True))
        pilot = bool(obs.get('pilot_override', False))
        overhead = bool(obs.get('overhead_clear', False))
        if obs.get('perception_fed') is not None and self.phase in ('face', 'retrace', 'return', 'detour', 'climb_over'):
            self._pad_available = bool(obs.get('perception_fed'))
        if obs.get('pad_skip_align_without_lock') is not None:
            self.cfg['pad_skip_align_without_lock'] = bool(obs.get('pad_skip_align_without_lock'))

        # Lazily ingest breadcrumbs on first executive tick if not pre-loaded.
        if not self._rel_crumbs and obs.get('breadcrumbs') and home_rec and home_rec.get('valid'):
            self.set_breadcrumbs(obs['breadcrumbs'], home_ne=(home_rec['n'], home_rec['e']))

        home_vec = None
        if home_rec and home_rec.get('valid') and pos_ned is not None and len(pos_ned) >= 2:
            if np.isfinite([home_rec['n'], home_rec['e'], pos_ned[0], pos_ned[1]]).all():
                home_vec = np.array([home_rec['n'] - pos_ned[0],
                                     home_rec['e'] - pos_ned[1]], dtype=np.float64)
        if obs.get('seen_ground') is not None and home_vec is not None:
            self._seen, self._seen_shared = obs['seen_ground'], True
            self._seen_pos = np.array([float(pos_ned[0]), float(pos_ned[1])])
        self._update_home_shift(t, obs.get('home_shift'), obs.get('home_pending'))
        perr = obs.get('pos_err_m')
        self._pos_err_m = float(perr) if perr is not None and np.isfinite(perr) else 0.0
        owed = obs.get('map_owed_m')
        self._map_owed_m = float(owed) if owed is not None and np.isfinite(owed) else 0.0
        if home_vec is not None:
            # home_true - pos_true = (home - pos_ekf) + (pos_ekf - pos_true)
            home_vec = home_vec + self._home_shift

        people = obs.get('dynamic_obs')
        if people is not None:
            # they come in the EKF frame; step() counts from home, with the home shift taken in
            people = [] if home_vec is None else [
                dict(p, pn=float(p['pn']) - float(pos_ned[0]) - float(home_vec[0]), pe=float(p['pe']) - float(pos_ned[1]) - float(home_vec[1]))
                for p in people if isinstance(p, dict) and p.get('pn') is not None and p.get('pe') is not None]

        if obs.get('vio_required', True):
            pos_src = obs.get('vio_source')
            if pos_src is None:
                pos_src = obs.get('pos_source')
        else:
            pos_src = None
        vio_q = obs.get('vio_q')
        if vio_q is None:
            vio_q = obs.get('vio_quality')
        v = self.step(
            t, home_vec, yaw, h, bins,
            mapped=obs.get('mapped'),
            fix=obs.get('fix'),
            fresh=fresh,
            pilot=pilot,
            overhead=overhead,
            pos_source=pos_src,
            vio_quality=vio_q,
            n_feat=obs.get('vio_n_feat'),
            ir_tex=obs.get('ir_tex'),
            dynamic_obs=people,
            vel_aided=bool(obs.get('vel_aided', False)),
        )

        if self.phase == 'cancel':
            mode = 'cancel'
        elif self.phase == 'land':
            mode = 'land'
        elif self.phase == 'hold':
            mode = 'hold'
        else:
            mode = 'vel_ned'

        new_events = list(self.events[self._seen_events:])
        self._seen_events = len(self.events)

        return {
            'mode': mode,
            'vn': float(v[0]),
            've': float(v[1]),
            'vd': float(v[2]),
            'yaw_rate': float(v[3]),
            'pn': None,
            'pe': None,
            'pd': None,
            'yaw': None,
            'phase': self.phase,
            'reason': self.reason,
            'fallback': bool(self.fallback),
            'request_land': self.phase == 'land',
            'request_hold': self.phase == 'hold',
            'request_rth': False,
            'done': self.phase in ('land', 'cancel'),
            'events': new_events,
            'meta': self.status_dict(),
        }


class RthHandoverGate(object):
    """Pure-Python PX4 v1.18 Offboard Handover state machine for RTH verification.

    Enforces docs/rth-precision-land.md handover semantics:
    - Never arms the FC.
    - Entry allowed ONLY from airborne Position mode with SB middle, valid
      home/local position/sensors, and centered sticks.
    - Pre-streams 20 Hz OffboardControlMode + current-pose TrajectorySetpoint
      for 2.0 s before issuing VEHICLE_CMD_DO_SET_MODE (1, 6).
    - Requires command acceptance + nav_state == OFFBOARD before commanding RTH.
    - Immediately cancels and stops streaming on fast stick override
      (MAN_OVERRIDE_SPD), SB down (Land), SB up (Takeoff/Hold), or any
      unexpected mode change. Requires a fresh request after cancel.
    """

    NAV_POSCTL = 2
    NAV_AUTO_TAKEOFF = 17
    NAV_AUTO_LOITER = 4
    NAV_OFFBOARD = 14
    NAV_AUTO_LAND = 18

    def __init__(self, prestream_s=2.0, ack_timeout_s=2.0, man_override_spd=1.0,
                 stick_deadband=0.14, stick_override_thresh=0.25, sensor_timeout_s=0.5):
        self.prestream_s = float(prestream_s)
        self.ack_timeout_s = float(ack_timeout_s)
        self.man_override_spd = float(man_override_spd)
        self.stick_deadband = float(stick_deadband)
        self.stick_override_thresh = float(stick_override_thresh)
        self.sensor_timeout_s = float(sensor_timeout_s)
        self.state = 'IDLE'
        self.reason = ''
        self.stream_active = False
        self.prestream_t0 = None
        self.mode_req_t0 = None
        self._mode_cmd_t = None
        self.mode_cmd_sent = False
        self.ack_ok = False
        self.hold_pose = None
        self._prev_sticks = None
        self._prev_t = None
        self._request_latched = False
        self._land_req_t0 = None
        self._land_cmd_t = None
        self._land_accepted = False
        self.nav = None

    def _stick_moving_fast(self, t, sticks):
        if sticks is None:
            return False
        s = np.asarray(sticks, dtype=np.float64)
        if s.size == 0 or not np.isfinite(s).all():
            return True
        if float(np.max(np.abs(s[:4]))) >= self.stick_override_thresh:
            return True
        if self._prev_sticks is not None and self._prev_t is not None and len(self._prev_sticks) >= len(s[:4]):
            dt = float(t) - self._prev_t
            if 1e-4 < dt < 0.5:
                n_ax = min(4, len(s), len(self._prev_sticks))
                rate = float(np.max(np.abs(s[:n_ax] - self._prev_sticks[:n_ax]))) / dt
                if rate >= self.man_override_spd:
                    return True
        return False

    def _sticks_centered(self, sticks):
        if sticks is None:
            return False
        s = np.asarray(sticks, dtype=np.float64)
        if len(s) < 4 or not np.isfinite(s[:4]).all():
            return False
        # All 4 primary stick axes (roll, pitch, yaw, throttle) must be centered within deadband.
        return bool(np.all(np.abs(s[:4]) <= self.stick_deadband))

    def check_entry(self, armed, landed, nav_state, sb_pos, home_rec, pos_valid,
                    sensors_fresh, sticks, h):
        fails = []
        if not armed:
            fails.append('disarmed')
        if landed or not np.isfinite(h) or h < 0.35:
            fails.append('not_airborne')
        if nav_state != self.NAV_POSCTL:
            fails.append('not_posctl')
        if sb_pos != 'mid':
            fails.append('sb_not_mid')
        if not (home_rec and home_rec.get('valid')):
            fails.append('home_invalid')
        if not pos_valid:
            fails.append('local_pos_invalid')
        if not sensors_fresh:
            fails.append('sensors_stale')
        if not self._sticks_centered(sticks):
            fails.append('sticks_not_centered')
        return len(fails) == 0, fails

    def request_rth(self, t, armed, landed, nav_state, sb_pos, home_rec, pos_ned,
                    yaw, h, pos_valid, sensors_fresh, sticks,
                    cruise_height=1.05, breadcrumbs=None, params=None):
        """Request RTH entry. Never arms. Fails cleanly if preconditions unmet."""
        ok, fails = self.check_entry(
            armed, landed, nav_state, sb_pos, home_rec, pos_valid, sensors_fresh, sticks, h)
        if (pos_ned is None or len(pos_ned) < 2
                or not np.isfinite([pos_ned[0], pos_ned[1], yaw, cruise_height]).all()
                or (len(pos_ned) >= 3 and not math.isfinite(float(pos_ned[2])))
                or float(cruise_height) < 0.25):
            ok = False
            if 'local_pos_invalid' not in fails:
                fails.append('local_pos_invalid')
        if not ok:
            self.state = 'REJECTED'
            self.reason = ','.join(fails)
            self.stream_active = False
            return False, self.reason

        self.nav = Return(home_rec['yaw'], height=cruise_height,
                          breadcrumbs=breadcrumbs, params=params)
        self.hold_pose = (float(pos_ned[0]), float(pos_ned[1]),
                          float(pos_ned[2]) if len(pos_ned) >= 3 else -float(h),
                          float(yaw))
        self.state = 'PRESTREAM'
        self.reason = ''
        self.stream_active = True
        self.prestream_t0 = float(t)
        self.mode_req_t0 = None
        self._mode_cmd_t = None
        self.mode_cmd_sent = False
        self.ack_ok = False
        self._land_req_t0 = None
        self._land_cmd_t = None
        self._land_accepted = False
        self._request_latched = True
        self._prev_sticks = np.asarray(sticks, dtype=np.float64).copy()
        self._prev_t = float(t)
        return True, 'prestream'

    def notify_mode_ack(self, accepted):
        if self.state == 'WAIT_OFFBOARD':
            if accepted:
                self.ack_ok = True
            else:
                self._abort('offboard_rejected')

    def _abort(self, reason, cancelled=False):
        self.state = 'CANCELLED' if cancelled else 'ABORTED'
        self.reason = str(reason)
        self.stream_active = False
        self._request_latched = False
        if self.nav is not None and cancelled:
            self.nav.phase = 'cancel'
            self.nav.reason = self.reason

    def step(self, t, armed, landed, nav_state, sb_pos, sticks, obs,
             fc_hb_age=0.0):
        """Advance handover gate one 20 Hz tick.

        Returns dict:
          state, stream_active, control_mode ('none'|'position'|'velocity'),
          setpoint (dict|None), send_cmd (tuple|None), rth_out (dict|None), reason
        """
        t = float(t)
        out = {
            'state': self.state,
            'stream_active': False,
            'control_mode': 'none',
            'setpoint': None,
            'send_cmd': None,
            'rth_out': None,
            'reason': self.reason,
        }
        if self.state in ('IDLE', 'REJECTED', 'ABORTED', 'CANCELLED', 'DONE'):
            self._prev_sticks = None if sticks is None else np.asarray(sticks, dtype=np.float64).copy()
            self._prev_t = t
            return out

        try:
            hb_age = float(fc_hb_age)
        except (TypeError, ValueError):
            hb_age = float('nan')
        if not math.isfinite(t) or not math.isfinite(hb_age):
            self._abort('invalid_timestamp_or_hb', cancelled=False)
            out['state'], out['reason'] = self.state, self.reason
            return out

        # Check heartbeat / arming / pilot takeover in all active/entering states.
        if not armed:
            self._abort('disarmed', cancelled=True)
            out['state'], out['reason'] = self.state, self.reason
            return out

        if sb_pos == 'down':
            self._abort('pilot_sb_land', cancelled=True)
            out['state'], out['reason'] = self.state, self.reason
            return out

        if sb_pos == 'up':
            self._abort('pilot_sb_takeoff_hold', cancelled=True)
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self._stick_moving_fast(t, sticks):
            self._abort('pilot_stick_override', cancelled=True)
            out['state'], out['reason'] = self.state, self.reason
            return out

        self._prev_sticks = None if sticks is None else np.asarray(sticks, dtype=np.float64).copy()
        self._prev_t = t

        if hb_age > self.sensor_timeout_s:
            self._abort('fc_heartbeat_lost', cancelled=False)
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self.state == 'PRESTREAM':
            if nav_state != self.NAV_POSCTL:
                self._abort('mode_changed_during_prestream', cancelled=True)
                out['state'], out['reason'] = self.state, self.reason
                return out
            out['stream_active'] = True
            out['control_mode'] = 'position'
            out['setpoint'] = {
                'pn': self.hold_pose[0], 'pe': self.hold_pose[1],
                'pd': self.hold_pose[2], 'yaw': self.hold_pose[3],
                'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0,
            }
            if t - self.prestream_t0 >= self.prestream_s:
                self.state = 'WAIT_OFFBOARD'
                self.mode_req_t0 = t
                self._mode_cmd_t = t
                self.mode_cmd_sent = True
                # PX4 VEHICLE_CMD_DO_SET_MODE (176), param1=1 (custom), param2=6 (OFFBOARD)
                out['send_cmd'] = ('DO_SET_MODE', 1, 6, 0)
            out['state'] = self.state
            return out

        if self.state == 'WAIT_OFFBOARD':
            if nav_state not in (self.NAV_POSCTL, self.NAV_OFFBOARD):
                self._abort('pilot_takeover_during_wait', cancelled=True)
                out['state'], out['reason'] = self.state, self.reason
                return out
            out['stream_active'] = True
            out['control_mode'] = 'position'
            out['setpoint'] = {
                'pn': self.hold_pose[0], 'pe': self.hold_pose[1],
                'pd': self.hold_pose[2], 'yaw': self.hold_pose[3],
                'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0,
            }
            if self.ack_ok and nav_state == self.NAV_OFFBOARD:
                self.state = 'ACTIVE'
            elif t - self.mode_req_t0 > self.ack_timeout_s:
                self._abort('offboard_timeout', cancelled=False)
                out['stream_active'] = False
                out['control_mode'] = 'none'
                out['setpoint'] = None
                if nav_state == self.NAV_OFFBOARD:
                    out['send_cmd'] = ('DO_SET_MODE', 1, 3, 0)
            elif (not self.ack_ok and nav_state != self.NAV_OFFBOARD
                  and self._mode_cmd_t is not None and (t - self._mode_cmd_t) >= 0.4):
                out['send_cmd'] = ('DO_SET_MODE', 1, 6, 0)
                self._mode_cmd_t = t
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self.state == 'ACTIVE':
            if nav_state != self.NAV_OFFBOARD:
                self._abort('pilot_or_fc_mode_change', cancelled=True)
                out['state'], out['reason'] = self.state, self.reason
                return out
            rth_out = self.nav.step_exec(obs)
            out['rth_out'] = rth_out
            if rth_out['mode'] == 'cancel':
                self._abort(rth_out['reason'] or 'cancelled', cancelled=True)
            elif rth_out['request_land']:
                self.state = 'LANDING'
                self._land_req_t0 = t
                self._land_cmd_t = t
                self.stream_active = True
                out['stream_active'] = True
                out['control_mode'] = 'velocity'
                out['setpoint'] = {'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0}
                # PX4 VEHICLE_CMD_DO_SET_MODE (176), param1=1, param2=4 (AUTO), param3=6 (LAND)
                out['send_cmd'] = ('DO_SET_MODE', 1, 4, 6)
            elif rth_out['request_hold']:
                self.state = 'HOLDING'
                self.reason = rth_out['reason']
                out['stream_active'] = True
                out['control_mode'] = 'velocity'
                out['setpoint'] = {'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0}
            else:
                out['stream_active'] = True
                out['control_mode'] = 'velocity'
                out['setpoint'] = {
                    'vn': rth_out['vn'], 've': rth_out['ve'],
                    'vd': rth_out['vd'], 'yaw_rate': rth_out['yaw_rate'],
                }
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self.state == 'HOLDING':
            if nav_state != self.NAV_OFFBOARD:
                self._abort('pilot_takeover_from_hold', cancelled=True)
                out['state'], out['reason'] = self.state, self.reason
                return out
            out['stream_active'] = True
            out['control_mode'] = 'velocity'
            out['setpoint'] = {'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0}
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self.state == 'LANDING':
            if nav_state == self.NAV_AUTO_LAND:
                # Auto.Land active on FC -> stop Offboard streaming.
                self._land_accepted = True
                self.stream_active = False
                if landed:
                    self.state = 'DONE'
            elif self._land_accepted or nav_state != self.NAV_OFFBOARD:
                self._abort('pilot_takeover_during_land', cancelled=True)
            else:
                if self._land_req_t0 is not None and (t - self._land_req_t0) > self.ack_timeout_s:
                    self._abort('land_mode_timeout', cancelled=False)
                    out['send_cmd'] = ('DO_SET_MODE', 1, 3, 0)
                else:
                    # Keep zero velocity stream briefly while FC switches to AUTO_LAND.
                    out['stream_active'] = True
                    out['control_mode'] = 'velocity'
                    out['setpoint'] = {'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0}
                    if self._land_cmd_t is not None and (t - self._land_cmd_t) >= 0.4:
                        out['send_cmd'] = ('DO_SET_MODE', 1, 4, 6)
                        self._land_cmd_t = t
            out['state'], out['reason'] = self.state, self.reason
            return out

        return out
