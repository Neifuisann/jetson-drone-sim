#!/usr/bin/env python3
"""Slow absolute position supervisor -> PX4 EKF2 (/fmu/in/vehicle_visual_odometry over uXRCE-DDS),
for the Kakute H7 drone on PX4 v1.17 (docs/vio-px4.md).

One Jetson node is the sole publisher of /fmu/in/vehicle_visual_odometry. PX4 EKF2 stays fast and
smooth on IMU + PB04 optical flow + rangefinder height; this node only nudges horizontal position
(and optionally yaw) slowly from a 2D lidar map (primary) or OpenVINS VIO (backup).

  python3 pos_supervisor.py [--lidar-map hall_map.npz] [--rate 8.0] [--v-nudge 0.05]
                            [--pos-std-hover 0.20] [--pos-std-lidar 0.35] [--pos-std-vio 0.45]
                            [--init-topic /ov_msckf/init_state] [--state-file /dev/shm/drone_vio/.vio_px4.json]
                            [--log /data/vio_px4] [--sim]

Why each default is what it is:
  position + yaw only (no velocity, no height)
                     log67_flight.ulg (2026-12-02) showed EV velocity fusion + VIO quality re-entry
                     caused EKF2 velocity resets and 0.27 motor-command steps in 20 ms (6.6-13.7 deg
                     tilt kicks). Velocity stays NaN (with VELOCITY_FRAME_BODY_FRD so PX4's
                     ev_control.cpp does not early-return before controlEvPosFusion). Rangefinder owns
                     z: EKF2_EV_CTRL omits VPOS, and position[2] echoes EKF z with variance 100 m^2
                     because PX4 EKF2.cpp:2282 requires ev_odom_pos.isAllFinite() to fuse x/y.
  source priority: lidar (rank-3) > VIO > none
                     In a hover the 2D lidar scan plane is nearly level and scan-to-map ICP runs in
                     ~22 ms on the Nano without VIO's lag, scale error, or runaway drift. Lidar ICP
                     uses the EKF pose as its prior (not VIO), so lidar keeps working even if OpenVINS
                     restarts or diverges. Rank < 3 (featureless corridor / open space) or missing map
                     falls back to VIO; if neither is healthy, publish nothing and let EKF2 fly on flow.
  --rate 8.0 Hz      Slow (5-10 Hz) while staying safely below PX4 v1.17's EV_MAX_INTERVAL = 200 ms
                     (common.h:71: starting_conditions_passing rejects dt >= 200 ms, and fusion stops
                     after 2 * EV_MAX_INTERVAL = 400 ms). 8 Hz (125 ms) leaves 75 ms jitter margin on
                     the Nano. Between 6 Hz lidar scans, fixes are dead-reckoned forward <= 0.35 s
                     using EKF velocity so timestamp_sample advances strictly monotonically.
  --v-nudge 0.05 m/s Maximum rate at which the published position may pull away from the EKF
                     (5 cm/s = 6.25 mm per 8 Hz tick). A 0.40 m drift after an outage eases back over
                     ~8-10 s instead of stepping the EKF or motor commands. --yaw-nudge 3.0 deg/s.
  --max-lead 0.25 m  Maximum distance between published position and EKF position (and --max-yaw-lead
                     10 deg). At pos_std >= 0.20 m and EKF2_EVP_GATE 3.0, innovation test ratio stays
                     < 0.2, so EKF2 never hits no_aid_timeout_max (1 s) and never forces a position
                     reset (ev_pos_control.cpp:269).
  reset_counter = 0  NEVER incremented. PX4 ev_control.cpp:52 treats any increment as a hard position
                     and yaw reset. Instead, VIO jumps, restarts, quality drops, and lidar <-> VIO
                     switches are absorbed internally by re-anchoring to the current EKF pose (or
                     into the unpaid offset corr_xy for lidar relocks), producing zero step.
  --pos-std-hover 0.20 m / --pos-std-lidar 0.22 m / --pos-std-lidar-yaw 0.90 m / --pos-std-vio 0.35 m
                     Large variance makes fusion gentle by construction (EKF2_EV_NOISE_MD 0 uses
                     max(msg_var, EKF2_EVP_NOISE^2); keep EKF2_EVP_NOISE 0.15 so these pass through).
                     Hover-hold tightens lidar to 0.20 m only when sticks are centred, speed < 0.10 m/s,
                     tilt < 10.0 deg, rank-3 fix, >= 28 matched points, inliers >= 0.60, held >= 0.5 s.
                     During in-place manual yaw (|wz| >= 10 deg/s, XY sticks centred, speed < 0.25 m/s,
                     EKF velocity healthy), lidar pos_std relaxes to --pos-std-lidar-yaw (0.90 m) while
                     yaw_std stays 0.10 rad: log31 (2026-12-18) showed tight 0.20 m lidar EV_pos across
                     PX4's 200 ms delayed fusion horizon + EKF2_TAU_POS=0.25 s created +260 ms position
                     phase lag vs EKF velocity (4.4 s orbit, 0.27 m max_ex), whereas loose EV_pos in the
                     same flight (Turn #5) and log17 Turn #3 held 0.08-0.12 m centroid radius. Pure yaw
                     stick keeps xy_sticks_centred=True so hover_calm jump absorption stays active.
  --vio-jump 0.25 m, --vio-ekf-err 0.35 m, --speed-max 2.5 m/s
                     log79/log80 (2026-12-03) had OpenVINS run away at ~1 m/s and step up to 3.76 m
                     while hovering. Any single-frame VIO jump > 0.25 m (or > (ekf_speed + 1.5)*dt),
                     speed > 2.5 m/s, or 1 s VIO-vs-EKF displacement discrepancy > max(0.35 m, 45% of
                     EKF motion) triggers immediate re-anchoring and rejects the bad frames.
  --q-recover 65, --q-hold 0.5 s
                     Same quality hysteresis as vio_px4.py (prevents flickering across EKF2_EV_QMIN 50).
                     When VIO recovers after a drop < 50, it re-anchors to the current EKF pose so drift
                     accumulated while unhealthy is never injected.
  --poll-hz 25       FC, VIO and feature topics are queued on an unspun node and drained 25 times a second
                     (and right before each publish tick) instead of waking rclpy's executor per message:
                     1.82 ms CPU per wake-up on the Nano, ~150 wake-ups/s here (2026-12-12, px4_cdr.PolledSubs).
                     Each message keeps its own DDS source time as "now". 0 = old per-message callbacks;
                     --sim always uses those (/clock time).
  landing hold       Land mode below 0.5 m, or ground contact / landed below 0.5 m after the drone was airborne
                     since arming: source "land", the published position stays where it was when the hold began
                     (no VIO, lidar or EKF-following holdover), pos_std 0.35 m, lead up to 0.6 m at 0.6 m/s.
                     log145 (2026-12-12): after touchdown VIO and holdover followed an EKF that slid 1.38 m on the
                     floor (belly video 0.01 m). Below 0.35 m the belly velocity also opens its gate (belly_vel.py).
                     Parked: a hold on at disarm stays on while the drone sits on the floor (HAGL < 0.25 m), through
                     the next arming, until airborne; lifting it (>= 0.25 m) ends it, so VIO tracks a carry. After a
                     touchdown and while parked disarmed the message also carries zero horizontal velocity (0.03 m/s). log146 (2026-12-12 evening):
                     the hold ended at disarm, the EKF had slid 1.35 m at up to 0.78 m/s (belly 0.01 m/s) and VIO
                     re-anchored onto it, so the self-built lidar map never matched in flights 2-3.
  --log DIR         With a self-built map also write pos_timing_*.csv: monotonic tick and local publish
                     intervals, including overlap with the first SelfMap.build (not save, indexing or rebuilds).
  --fusion-shadow   With --log, compare a continuous XY estimate using FC sample time. CSV only.
  --lidar-stale-s 1.2 s  A lidar fix stays usable this long, carried forward with the EKF's motion, plus
                     --lidar-drop-grace-s 0.35 s grace (at pos_std 0.35 m) when active_source is already lidar
                     and not lost: eliminates sub-1 Hz lidar <-> VIO bounce re-anchors (log13 had 118 re-anchors
                     in 324 s, over half sub-1 Hz lidar bounces). Fixes arrive 0.24-0.44 s after scan time; a
                     relock candidate also seeds the next scan's ICP (did_search 3 in the lidar CSV).
  --self-map-proc    Run SelfMap GridMap.build() + _thick_wall_tables() + .npz save in a low-priority
                     (nice 10) worker process forked BEFORE rclpy.init() with cv2 pre-imported at startup.
                     On 3/3 Dec 14-15 flights (log0, sess229, log13), Build #1 in a Python thread imported cv2
                     for the first time and held the GIL for 967-2014 ms (> 400 ms PX4 EV timeout), causing an
                     airborne xy_reset_counter++ every flight (and 203-250 ms EV gaps on later rebuilds).
  VIO velocity fallback (--vio-vel-std 0.25 m/s, --vio-vel-max-lead 0.55 m/s)
                     log25 (2026-12-16): over a smooth/shiny floor patch belly_vel gated itself out (NaN),
                     leaving MTF-01 optical flow as EKF2's sole velocity sensor; MTF-01 aliased with wrong
                     sign (+0.37..+1.12 m/s at q=98..113) and dragged EKF2 vx from -0.77 to +0.89 m/s. When
                     belly_vel is None in flight, publish smoothed healthy OpenVINS velocity (rotated to body
                     FRD, std = 0.25 + 0.12*speed, clamped within 0.55 m/s of EKF so it always passes PX4's
                     EKF2_EVV_GATE=3 without log67 velocity resets).
  EKF poison guard (--ekf-phys-err 0.38 m/s)
                     log25 (2026-12-16): once MTF-01 poisoned EKF2 vx (1 s tilt F=ma violation 0.46-0.82 m/s
                     vs normal flight <= 0.34 m/s across log19/20/25), the vio_ekf_err check blamed truthful
                     OpenVINS and re-anchored it 5x onto the poisoned EKF. Compare both EKF and VIO 1 s
                     velocity changes against tilt-integrated acceleration a_tilt = R_z(yaw)[-g*tan(pitch),
                     g*tan(roll)] - 0.15*v; if EKF violates F=ma (> 0.38 m/s, latched 6 s until converged)
                     while VIO obeys F=ma (<= 0.40 m/s) with good features, keep VIO locked instead of
                     re-anchoring onto the corrupted EKF. Real VIO runaways (log79/80) still violate F=ma
                     while EKF obeys it and are caught identically.
  Flight #6 (log26, 2026-12-16) in-air drift & lidar optimizations:
                     (1) Hover drift clamping: raised hover_calm sudden-jump absorption from 0.04 -> 0.12 m
                         and fixed zero-crossing innovation sign pinning so real hover drift reaches EKF
                         instead of growing corr_xy (Seg 6 had 29 cm real drift swallowed into corr=0.80 m).
                     (2) Locked lidar search & CPU: do not run wide grid search while already locked on a
                         valid rank-3 local ICP fix (log26 ran 139 locked searches, burning 52% of 1 Nano
                         core and walking +0.64 m onto a false corridor alias); throttle out-of-map searches.
                     (3) AutoMap frontier extension & matching: decouple extend_min_inl=0.55 (with lxy0>=12,
                         dxy<=0.20 m, da<=5 deg, period 8 s; Strategy A slide_stable_r3 when raw_ekf verified)
                         from match min_inl=0.60 / max_res_m=0.055 (<= 1 grid cell cleanly above float32(0.05);
                         calibrated for cross-flight clutter with 0/28 cross-room FP). Uses up to 8 farthest-point
                         spatial anchors (AM-05), 3x3x5 fine peak refinement before ICP (AM-01), novel-only
                         extension + min_hits=3 + max_occ=8000 cap (AM-03), and exact 2000-row pose history cap
                         (AM-04). Fast local-first takeoff anchor pass cuts matching latency on the Nano.
                     (4) Velocity-aided holdover (--holdover-vel-s 9.0): when belly_vel is actively aiding
                         EKF2, hold EV_pos at pos_std=1.50 m up to 9 s during brief VIO feature dips so PX4
                         does not stop EV_pos and trigger startEvPosFusion() xy_reset_counter++.
                     (5) VIO velocity lag compensation: propagate differentiated OpenVINS velocity forward
                         from its window midpoint (~250 ms behind) via tilt F=ma integral (zero EKF vel feedback).
  Flight #2 (log31, 2026-12-18) dim-room VIO, AutoMap, and sparse-lidar optimizations:
                     (1) Dim-room VIO feature curve (--feat-min 2 --feat-good 8, was 3 / 10): rec_20261218_134722
                         showed OpenVINS 1 s accuracy at feat 5-7 (p50 0.032-0.045 m, p90 0.096-0.126 m) matched
                         feat >= 8 (0.030 / 0.101 m), while n <= 4 degraded; n <= 4 remains rejected (q <= 33),
                         n = 5 stays usable (q = 50 at gentle pos_std 0.45 m), and n = 6 recovers (q = 66 >= 65),
                         eliminating both airborne holdover->none EKF XY resets in log31.
                     (2) AutoMap repeatable-cell gating (extend_min_new_cells=6, fast_frontier >= 10 cells with
                         >= extend_min_hits hits): stops 1-cell transient-ray rebuild spam (log31 ran 24 rebuilds
                         / 26.1 s CPU, 10 adding 0-4 cells) while still extending promptly into new rooms.
                     (3) Locked sparse rank-3 lidar tracking (18 <= n < 24 when already locked, inl >= 0.65,
                         lxy0 >= 1.5*thr, gentle pos_std 0.28 m; relock stays strict) + out-of-map bbox overlap
                         check + consecutive-unusable search backoff + skip impossible wide_search when
                         n_raw < relock_min_pts (cuts log31 did_search Nano CPU burn without missing relocks).
  Flight #11 (2026-12-19, > 6 m sparse lidar & RTH 2 blackout bridging):
                     (1) Adaptive multi-scan super-scan (--lidar-window 5, KISS-ICP 6 cm voxel downsampling,
                         Vizzo et al. RA-L 2023): zero-overhead pass-through when n_raw >= 36, accumulates 3-5
                         deskewed scans when n_raw < 36 so 10-18 pt 4-12 m S2 Pro scans become 45-70 voxel
                         super-scans instead of being dropped pre-ICP at n_raw < 16.
                     (2) Safe VIO-anchored AutoMap frontier extension (AutoMap.record_frontier_scan): breaks the
                         rank-3 deadlock when flying past a takeoff-only map while F=ma-verified VIO (q >= 80,
                         n_feat >= 8, <= 12 s / 6 m since rank-3) and existing-wall residual (<= 6 cm) agree;
                         retains >= 3-hit repeatable-cell gating and anti-smear speed/tilt/gyro bounds.
                     (3) Local-submap lidar odometry + belly_vel blackout bridge (source="lidar_odom",
                         --odom-bridge-max-s 45.0, --odom-bridge-max-std 1.10): anchored silently to the last
                         trusted lidar/VIO pose via scan_loc.LocalSubmapOdom (0 ms ICP while locked), bridges
                         extended out-of-map VIO blackouts (matching RTH 2's 49.6 s blackout) with rank-3 +
                         rank-2 corridor support, monotonic pos_std growth (0.38..1.10 m), belly_vel agreement
                         recovery (<= 0.30 m/s), and periodic dense submap-to-global relock (~2 s).
                     (4) Optional D430 virtual 2D lidar slice fusion (--depth-vlidar, scan_loc.merge_virtual_lidar),
                         opt-in 5-state Student-t/Huber FusionEKF (--fusion-ekf) + XFeat visual reloc UDP
                         (--visual-reloc-udp), opt-in causal belly calibration (--online-cal), and additive
                         .vio_px4.json telemetry (vio_n_feat, lidar_n_raw, lidar_superscan_n, lidar_odom_age_s,
                         fusion_s_belly, fusion_theta_belly_deg, visual_reloc_age_s, visual_reloc_n, submap_relock_n).
  --lidar-drift      Long legs without a saved map (2026-12-23, off by default, not flown): gauss_odom.LidarDrift runs on
                     every scan, moves VIO's anchor by <= 0.10 m/s to take its drift out, and carries the position as
                     "lidar_odom" when VIO drops out. Needs belly or VIO speed. 9 flown bags without a map: median error
                     0.83 -> 0.47 m. SITL, 110 m one way: 3 of 3 arrive, 0.7-1.3 m off; 0 of 3 without it.
  --belly-drift      While VIO is the position source, mix 0.6 of the belly camera's speed into it (2026-12-30, off by default, not
                     flown). 21 flights, dead reckoning against the lidar: 0.47 -> 0.39 m after 10 s, 0.68 -> 0.61 m after 20 s.
  ESC telemetry      Subscribes gracefully to /fmu/out/esc_status (when published by PX4 dds_topics.yaml) and
                     exposes fc.esc + top-level esc_max_c / esc_temps_c in .vio_px4.json (ignores AM32 EDT
                     esc_voltage which drifted 16.5 -> 21.8 V with heat in log13).
  --stale-s 0.5 s    Never publish stale lidar or VIO data. Timestamps use PX4's timesync (UXRCE_DDS_SYNCT
                     1 on the drone, verified within 2 s of ROS clock; measured from vehicle_attitude
                     in --sim where SYNCT 0).

Inputs: /fmu/out/vehicle_attitude, /fmu/out/vehicle_local_position(_v1), /fmu/out/manual_control_setpoint,
/fmu/out/esc_status (optional), /scan (with --lidar-map), /ov_msckf/poseimu, /ov_msckf/points_msckf|slam.
Output: /fmu/in/vehicle_visual_odometry (px4_msgs VehicleOdometry), optional /ov_msckf/init_state.
Python 3.6-safe (numpy + stdlib in PositionSupervisor; rclpy/px4_msgs imported only in main()).
"""
import argparse
import bisect
import collections
import json
import math
import multiprocessing
import os
import signal
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "loopclose"))

from vio_mavlink import mat_from_quat, matmul, matvec, ov_to_frd, rot_z, wrap_pi, yaw_of  # noqa: E402
from xy_fusion import FusionEKF, limited  # noqa: E402

NAN = float("nan")
# EV velocity std sent while the drone sits on the floor after a flight (land_state "zero velocity", log146)
ZERO_VEL_STD = 0.03


def _json_safe(val):
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC-8259 JSON."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return dict((k, _json_safe(v)) for k, v in val.items())
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    return val


def cloud_count(b):
    """width x height of a serialized (CDR) sensor_msgs/PointCloud2 without decoding points."""
    if not b or len(b) < 24:
        return 0
    try:
        e = "<" if b[1] == 1 else ">"
        n = struct.unpack_from(e + "I", b, 12)[0]
        o = 16 + n
        o += (-(o - 4)) % 4
        if o < 16 or o + 8 > len(b):
            return 0
        h, w = struct.unpack_from(e + "II", b, o)
        return h * w
    except (struct.error, IndexError, TypeError):
        return 0


GYRO_GAP_MAX_S = 2.0


def yaw_over_gap(dt, yaw0, yaw1, rate0, rate1, reset):
    """Heading change (rad) over a gap of dt s in the FC data, from the FC's own attitude before and after it.
    The turn inside a gap used to be dropped: 8 deg at the median, 21 deg at the 95th percentile for 0.6 s while turning (8 flights,
    2026-12-23). The attitude gives it within 0.3 deg. reset: the EKF reset something meanwhile. If that moved the heading,
    the attitude says nothing about the turn, so then the mean turn rate is used (2 deg at the 95th percentile)."""
    d = wrap_pi(yaw1 - yaw0)
    r = 0.5 * (rate0 + rate1) * dt
    if reset and abs(wrap_pi(d - r)) > math.radians(5.0):
        return r
    return d


def rpy_from_q_wxyz(w, x, y, z):
    """Hamilton quaternion (w, x, y, z) -> (roll, pitch, yaw) rad (ZYX intrinsic)."""
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def tilt_deg_from_q_wxyz(w, x, y, z):
    """Total tilt angle from vertical in degrees."""
    cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(cos_t))


def quat_from_rpy_wxyz(roll, pitch, yaw):
    """(roll, pitch, yaw) rad -> Hamilton quaternion (w, x, y, z)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    if w < 0.0:
        return (-w, -x, -y, -z)
    return (w, x, y, z)


def rot2_xy(angle, x, y):
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def deskew_scan_yaw(L, beam_angles, wz_ned, scan_time, yaw_off=0.0, ref_frac=0.5):
    """Un-skew a clockwise YDLIDAR S2 revolution in FLU body frame using gyro yaw rate.

    ydlidar_s2.py stamps each scan at the revolution's first packet (lidar 0 deg mark) and sweeps
    clockwise over scan_time (~0.167 s at 6 Hz), publishing CCW angles a = -rad(cw_deg) + yaw_off.
    Rotating each beam by d_yaw_flu = (-wz_ned) * (frac - ref_frac) * scan_time projects all beams
    to the exact body FLU frame at t_ref = t_start + ref_frac * scan_time (removes 7.5 deg / +-26 cm
    smear at 45 deg/s yaw; no-op when scan_time <= 0 or |wz_ned| * scan_time < 0.5 deg).
    """
    if L is None or len(L) == 0:
        return L
    if not (math.isfinite(wz_ned) and math.isfinite(scan_time)) or scan_time <= 0.0:
        return L
    st = max(0.03, min(0.50, float(scan_time)))
    wz = max(-3.5, min(3.5, float(wz_ned)))
    if abs(wz) * st < math.radians(0.5):
        return L
    ang = np.asarray(beam_angles, dtype=float)
    if len(ang) != len(L):
        return L
    frac = (-(ang - float(yaw_off)) / (2.0 * math.pi)) % 1.0
    d_yaw_flu = (-wz) * (frac - float(ref_frac)) * st
    c = np.cos(d_yaw_flu)
    s = np.sin(d_yaw_flu)
    return np.column_stack((c * L[:, 0] - s * L[:, 1], s * L[:, 0] + c * L[:, 1]))


def _thick_wall_tables_of(g):
    """scan_loc.GridMap.load() precomputes the ICP's wall tables; a map built in memory needs the same."""
    from scan_loc import _thick_wall_tables
    return _thick_wall_tables(g)


def _atomic_save_grid(g, path, poses=None, rmax=11.5):
    """Save GridMap atomically via a sibling .tmp.npz + os.replace so a crash/power cut never
    corrupts an existing map. Returns save_note string."""
    if not path:
        return ""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d or ".", ".tmp_%d_%s" % (os.getpid(), os.path.basename(path)))
    if not tmp.endswith(".npz"):
        tmp += ".npz"
    extra = {"rmax": np.array(float(rmax))}
    if poses is not None and len(poses) > 0:
        extra["poses"] = np.asarray(poses, dtype=float)
    try:
        g.save(tmp, **extra)
        if not os.path.isfile(tmp) or os.path.getsize(tmp) < 500:
            raise OSError("atomic map save produced empty/tiny file")
        os.replace(tmp, path)
        return ", saved %s" % path
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def discover_candidate_maps(map_dir, max_candidates=8, min_bytes=2048, max_bytes=25 * 1024 * 1024):
    """Scan map_dir for valid saved .npz maps, newest first, capped at max_candidates so Nano RAM/CPU stay lean.
    The largest file always keeps a slot (the last one), so a run of small new auto_map_*.npz files never pushes the
    full merged map out of the search (flight #13, 2026-12-21)."""
    if not map_dir or not os.path.isdir(map_dir):
        return []
    found = []
    try:
        names = os.listdir(map_dir)
    except OSError:
        return []
    for fn in names:
        if fn.startswith(".") or not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
            continue
        p = os.path.join(map_dir, fn)
        try:
            st = os.stat(p)
        except OSError:
            continue
        if not os.path.isfile(p):
            continue
        if st.st_size < min_bytes or st.st_size > max_bytes:
            continue
        found.append((st.st_mtime, p, st.st_size))
    found.sort(key=lambda x: x[0], reverse=True)
    cap = int(max(1, max_candidates))
    top = found[:cap]
    if cap >= 2 and len(found) > cap:
        big = max(found, key=lambda x: x[2])
        if big not in top:
            top[-1] = big
    return [f[1] for f in top]


def _probe_union(scans_body, ekf_poses, cell=0.06):
    """All probe scans in the body frame of scan 0 (moved by the EKF between them), one point per cell.
    One S2 scan in the hall has only 40-60 points; the joined scan finds the right place more often (2026-12-22)."""
    x0, y0, h0 = [float(v) for v in ekf_poses[0][:3]]
    c0, s0 = math.cos(h0), math.sin(h0)
    out = []
    for L, ek in zip(scans_body, ekf_poses):
        L = np.asarray(L, dtype=np.float64)
        L = L[np.isfinite(L).all(axis=1)] if len(L) else L
        if len(L) == 0 or not all(math.isfinite(float(v)) for v in ek[:3]):
            continue
        dx, dy, dh = float(ek[0]) - x0, float(ek[1]) - y0, float(ek[2]) - h0
        ch, sh = math.cos(dh), math.sin(dh)
        out.append(np.column_stack([
            ch * L[:, 0] - sh * L[:, 1] + c0 * dx + s0 * dy,
            sh * L[:, 0] + ch * L[:, 1] - s0 * dx + c0 * dy]))
    if not out:
        return np.zeros((0, 2))
    P = np.concatenate(out, axis=0)
    _, idx = np.unique(np.round(P / cell).astype(np.int64), axis=0, return_index=True)
    return P[np.sort(idx)]


# A saved map with this many times the wall cells of another counts as the fuller map of the place, and wins when both
# match, unless its mean inlier share is more than MAP_COVER_INL_SLACK lower.
MAP_COVER_RATIO = 1.5
MAP_COVER_INL_SLACK = 0.20


def _fuller_map_wins(new_occ, new_inl, new_sc, old_occ, old_inl, old_sc):
    """True when the new match replaces the old one: a much fuller map wins, similar maps compare by score."""
    if new_occ >= MAP_COVER_RATIO * old_occ:
        return new_inl >= old_inl - MAP_COVER_INL_SLACK
    if old_occ >= MAP_COVER_RATIO * new_occ:
        return new_inl > old_inl + MAP_COVER_INL_SLACK
    return new_sc > old_sc


def _grid_to_payload(g, tw, elapsed, save_note="", extra=None):
    return {
        "origin": g.origin, "res": g.res, "occ": g.occ, "dist": g.dist, "near": g.near,
        "normal": g.normal, "linear": g.linear, "cellpt": g.cellpt,
        "thick_tables": tw, "elapsed": float(elapsed), "save_note": str(save_note),
        "extra": extra if extra is not None else {},
    }


def _payload_to_grid(res_obj, poses_f64=None):
    from scan_loc import GridMap
    g = GridMap(res_obj["origin"], res_obj["res"], res_obj["occ"], res_obj["dist"],
                res_obj["near"], res_obj["normal"], res_obj["linear"], cellpt=res_obj["cellpt"])
    g._thick_tables = res_obj["thick_tables"]
    ex = dict(res_obj.get("extra") or {})
    if poses_f64 is not None and "poses" not in ex:
        ex["poses"] = poses_f64
    if "rmax" not in ex:
        ex["rmax"] = np.array(11.5)
    g.extra = ex
    return g


def _extract_grid_occ_points(g):
    """Return (M, 2) float32 world coordinates of every occupied cell in GridMap g.
    Clamps sub-cell centroids 5% inside each cell so float32 rounding + GridMap.build
    truncation never merges adjacent wall cells (eliminates occ_shrunk in log19)."""
    oy, ox = np.nonzero(g.occ)
    if len(oy) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    res = float(g.res)
    lo_x = float(g.origin[0]) + (ox.astype(np.float64) + 0.05) * res
    hi_x = float(g.origin[0]) + (ox.astype(np.float64) + 0.95) * res
    lo_y = float(g.origin[1]) + (oy.astype(np.float64) + 0.05) * res
    hi_y = float(g.origin[1]) + (oy.astype(np.float64) + 0.95) * res
    if g.cellpt is not None:
        pts = g.cellpt[oy, ox].astype(np.float64)
        fin = np.isfinite(pts).all(axis=1)
        if fin.all():
            cx = np.clip(pts[:, 0], lo_x, hi_x)
            cy = np.clip(pts[:, 1], lo_y, hi_y)
            return np.stack([cx, cy], 1).astype(np.float32)
    wx = float(g.origin[0]) + (ox.astype(np.float64) + 0.5) * res
    wy = float(g.origin[1]) + (oy.astype(np.float64) + 0.5) * res
    return np.stack([wx, wy], 1).astype(np.float32)


def _scan_med_residual(m, L, pose):
    """Median point-to-wall distance (m) for points within 0.5 m of occupied walls."""
    c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
    W = np.empty((len(L), 2), dtype=np.float64)
    W[:, 0] = c * L[:, 0] - s * L[:, 1] + float(pose[0])
    W[:, 1] = s * L[:, 0] + c * L[:, 1] + float(pose[1])
    ok, d, _, _, _ = m.lookup(W)
    use = ok & np.isfinite(d) & (d < 0.5)
    if int(use.sum()) < 8:
        return 1e9
    return float(np.median(d[use]))


def _map_occ_pts(m):
    """Lazily cache occupied cell centres (N, 2) in world metres for polar-visibility scoring."""
    pts = getattr(m, "_occ_pts_f64", None)
    if pts is not None:
        return pts
    oy, ox = np.nonzero(m.occ)
    if len(ox) == 0:
        pts = np.zeros((0, 2), dtype=np.float64)
    else:
        pts = np.column_stack([
            float(m.origin[0]) + (ox.astype(np.float64) + 0.5) * float(m.res),
            float(m.origin[1]) + (oy.astype(np.float64) + 0.5) * float(m.res),
        ])
    m._occ_pts_f64 = pts
    return pts


def _sota_scan_metrics(m, L, pose, n_bins=72):
    """Compute polar-visibility & multi-scale GM chamfer consistency metrics (Python 3.6.9 + NumPy, ~0.12 ms).
    Projects static map occupied cells and live scan beams into 72 5-deg polar bins with a 3-bin (+-5 deg)
    grazing envelope to reject wrong rooms (wall piercing / free-space contradiction) while unlocking
    partial-overlap cross-flight same-room locks."""
    empty = {
        "n_L": 0, "n_inl10": 0, "n_inl15": 0, "inl10": 0.0, "inl15": 0.0,
        "chamfer_gm": 0.0, "med_res": 1e9, "az_sectors": 0, "oob_frac": 1.0,
        "polar_nb": 0, "polar_agree": 0.0, "polar_pierce": 1.0,
        "polar_short": 0.0, "polar_conflict": 1.0, "polar_miss_env": 1.0,
    }
    if m.nx <= 0 or m.ny <= 0 or m.res <= 0.0 or int(n_bins) < 1:
        return empty
    try:
        px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    except (TypeError, ValueError, IndexError):
        return empty
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pyaw)):
        return empty
    L_arr = np.asarray(L, dtype=np.float64)
    if L_arr.ndim != 2 or L_arr.shape[1] < 2 or len(L_arr) == 0:
        return empty
    fin_l = (np.isfinite(L_arr[:, 0]) & np.isfinite(L_arr[:, 1])
             & (np.abs(L_arr[:, 0]) < 1e100) & (np.abs(L_arr[:, 1]) < 1e100))
    if not fin_l.all():
        L_arr = L_arr[fin_l]
    n_L = len(L_arr)
    if n_L == 0:
        return empty
    c, s = math.cos(pyaw), math.sin(pyaw)
    rx = c * L_arr[:, 0] - s * L_arr[:, 1]
    ry = s * L_arr[:, 0] + c * L_arr[:, 1]
    Wx = rx + px
    Wy = ry + py

    ox, oy = float(m.origin[0]), float(m.origin[1])
    inv_res = 1.0 / float(m.res)
    nx_m, ny_m = int(m.nx), int(m.ny)
    dist_flat = getattr(m, "_sota_dist_flat", None)
    if dist_flat is None:
        dist_flat = np.ascontiguousarray(m.dist, dtype=np.float32).ravel()
        m._sota_dist_flat = dist_flat

    fx = np.floor((Wx - ox) * inv_res)
    fy = np.floor((Wy - oy) * inv_res)
    ok = np.isfinite(fx) & np.isfinite(fy) & (fx >= 0.0) & (fx < nx_m) & (fy >= 0.0) & (fy < ny_m)
    d = np.full(n_L, 1e9, dtype=np.float64)
    if np.any(ok):
        fi = fy[ok].astype(np.int32) * nx_m + fx[ok].astype(np.int32)
        d[ok] = dist_flat[fi].astype(np.float64)

    m10 = ok & np.isfinite(d) & (d < 0.105)
    m15 = ok & np.isfinite(d) & (d < 0.155)
    n_inl10 = int(m10.sum())
    n_inl15 = int(m15.sum())
    inl10 = float(n_inl10) / float(n_L)
    inl15 = float(n_inl15) / float(n_L)
    oob_frac = float((~ok).sum()) / float(n_L)

    in_band = ok & np.isfinite(d) & (d < 0.50)
    d_safe = np.where(in_band, d, 0.0)
    gm_vals = np.where(in_band, 1.0 / ((1.0 + (d_safe / 0.10) ** 2) ** 2), 0.0)
    chamfer_gm = float(gm_vals.mean())
    med_res = float(np.median(d[in_band])) if int(in_band.sum()) >= 8 else 1e9

    if n_inl15 > 0:
        ang = np.arctan2(L_arr[m15, 1], L_arr[m15, 0])
        bins = np.floor((ang + math.pi) / (2.0 * math.pi) * 12.0).astype(np.int32) % 12
        az_sectors = int((np.bincount(bins, minlength=12) >= 2).sum())
    else:
        az_sectors = 0

    pts_w = _map_occ_pts(m)
    r_map = np.full(n_bins, np.inf, dtype=np.float64)
    if len(pts_w) > 0:
        dmx = pts_w[:, 0] - px
        dmy = pts_w[:, 1] - py
        bmx = c * dmx + s * dmy
        bmy = -s * dmx + c * dmy
        rm = np.hypot(bmx, bmy)
        okm = (rm >= 0.35) & (rm <= 11.5)
        if np.any(okm):
            am = np.arctan2(bmy[okm], bmx[okm])
            bm = np.floor((am + math.pi) / (2.0 * math.pi) * float(n_bins)).astype(np.int32) % n_bins
            np.minimum.at(r_map, bm, rm[okm])

    rs = np.hypot(L_arr[:, 0], L_arr[:, 1])
    oks = np.isfinite(rs) & (rs >= 0.35) & (rs <= 11.5)
    r_sc = np.full(n_bins, np.inf, dtype=np.float64)
    if np.any(oks):
        as_ = np.arctan2(L_arr[oks, 1], L_arr[oks, 0])
        bs = np.floor((as_ + math.pi) / (2.0 * math.pi) * float(n_bins)).astype(np.int32) % n_bins
        np.minimum.at(r_sc, bs, rs[oks])

    both = np.isfinite(r_map) & np.isfinite(r_sc)
    nb = int(both.sum())
    if nb >= 8:
        r_map_b = r_map[both]
        r_sc_b = r_sc[both]
        dr = r_sc_b - r_map_b
        r_map_min3 = np.minimum(r_map, np.minimum(np.roll(r_map, 1), np.roll(r_map, -1)))
        r_map_max3 = np.maximum(r_map, np.maximum(np.roll(r_map, 1), np.roll(r_map, -1)))
        polar_agree = float((np.abs(dr) <= 0.20).mean())
        polar_pierce = float((r_sc_b > (r_map_max3[both] + 0.55)).mean())
        polar_short = float((r_sc_b < (r_map_min3[both] - 0.55)).mean())
        polar_conflict = polar_pierce + polar_short
        ok_env = (r_sc_b >= (r_map_min3[both] - 0.22)) & (r_sc_b <= (r_map_max3[both] + 0.22))
        polar_miss_env = 1.0 - float(ok_env.mean())
    else:
        polar_agree = 0.0
        polar_pierce = 1.0
        polar_short = 0.0
        polar_conflict = 1.0
        polar_miss_env = 1.0

    return {
        "n_L": n_L, "n_inl10": n_inl10, "n_inl15": n_inl15,
        "inl10": inl10, "inl15": inl15, "chamfer_gm": chamfer_gm,
        "med_res": med_res, "az_sectors": az_sectors, "oob_frac": oob_frac,
        "polar_nb": nb, "polar_agree": polar_agree, "polar_pierce": polar_pierce,
        "polar_short": polar_short, "polar_conflict": polar_conflict,
        "polar_miss_env": polar_miss_env,
    }


# Saved-map lock rule (2026-12-22, 12 flight bags of 2026-12-19..21 against hall_merged_20261220.npz, right = within 1 m
# and 15 deg of lidar_truth.py): the old rule (3 of 4 single scans agree, no look at other places that fit) gave 501 right
# and 113 wrong locks on the merged map of 2026-12-20, some 13 m or 180 deg off, from tries spread over the flights.
# This one: 376 right / 1 wrong of 665 tries on that map, 228 / 0 on maps from hall_map_build.py that leave out the flight
# being tested. The limits were set on these same flights, all in one hall.
MATCH_MIN_SCORE = 0.35    # joined-scan wall fit minus 0.5 x share of beams that go through walls
MATCH_MIN_MARGIN = 0.09   # lead over the best other place (> 1 m or > 20 deg away)
MATCH_MIN_INL = 0.60       # points on a wall (_range_aware_inliers); the made-up wrong rooms of the tests reach 0.47-0.55.
                           # 0.40 will do when nothing contradicts the map: half of the scan may look into unmapped ground
MATCH_MAX_CONFLICT = 0.50  # share of 5 deg sectors where the scan ends > 0.55 m before or behind the map's wall
MATCH_VIEWS = 6            # joined scans kept from spots >= MATCH_VIEW_GAP_M apart, to test a place against (_best_place)
MATCH_VIEW_GAP_M = 1.5
MATCH_VIEW_MIN = 0.10      # a place where the earlier scans fit nothing (off the map, through walls) is not a match.
#   The oldest view (take-off, on every map) must pass alone too: a first lock 27 deg off in heading is 7 m off at 14 m and would
#   lose to a look-alike there (2026-12-23: time in a wrong place -11 to -15 % in that case, unchanged otherwise)
MATCH_AGREE_M = 0.80      # two separate scan windows must give the same place
MATCH_AGREE_RAD = 0.15
# A map from one flight has few walls, so its right place is often refused: 34 % of the first tries pass. But a repeated route
# starts where the first flight started, so near that spot (any heading) a lower fit is enough: 57 % pass. Of 1,812 tries from
# more than 2 m away, 0.1 % were accepted, and two windows have to agree. 2026-12-24, journal 2026-12-22 section 33.
START_M = 1.2             # how far from the taught take-off spot
START_REACH_M = 1.0       # only while the drone is still this close to its own take-off spot
START_MIN_SCORE = 0.25
START_MIN_INL = 0.50
START_MAX_CONFLICT = 0.90
# A map file can name the spots flights take off from ("start", written by real/laptop/map_start.py). The hall looks the same again 14 m
# further on, and a wrong lock there puts the take-off 14 m from any spot, a right one within 1.3 m (15 bags of 2026-12-23/24). So a
# place counts only if this flight would have started at such a spot, and rivals that fail this do not count against it. Off when
# the take-off is not known (program started in the air, EKF jump). From any other spot such a map is not used. 2026-12-25, journal section 44.
HOME_SPOT_M = 1.5         # take-off by this lock to the nearest spot
HOME_SPOT_PER_M = 0.12    # and this much more per metre flown out: 5 deg of heading error are 0.9 m at 10 m
HOME_MIN_SCORE, HOME_MIN_INL, HOME_MAX_CONFLICT = 0.35, 0.60, 0.50
# Once one map on the drone names spots, a map from a single flight counts only for take-offs near that flight's own (same distances).
# With the five maps on the Jetson, rec_20261224_123946 was put 14.7 m off by auto_map_20261216_101648 after 45 s (2026-12-26).
HOME_SAME_M = 4.0         # a take-off this near the last one is from the same spot (0.4-1.4 m apart by the EKF in the sessions of flights #15-#19)
HOME_MIN_MARGIN = MATCH_MIN_MARGIN  # lead over the best other place that passes the test above
FRAME_STEP_M = 0.10       # EKF position resets up to this leave lidar pictures and maps sharp: 189 of 206 in flight (2026-12-24)


def _se2_mul(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap_pi(a[2] + b[2]))


def _se2_inv(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap_pi(-a[2]))


def _same_place(ta, tb, ekf):
    """True when two map <- EKF transforms put the drone (EKF pose ekf) at the same map pose."""
    pa, pb = _se2_mul(ta, ekf), _se2_mul(tb, ekf)
    return math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= MATCH_AGREE_M and abs(wrap_pi(pa[2] - pb[2])) <= MATCH_AGREE_RAD


LIDAR_SIGMA_PER_M = 0.012   # YDLIDAR S2 range noise (1 sigma) in the hall: 0.05 m at 4-6 m, 0.10 m at 10.5 m, 0.14 m at 12 m


def _range_aware_inliers(m, L, fix):
    """Count a point as on the wall within max(0.10 m, 2 sigma of the lidar's noise at its range), in place of 0.10 m for
    all. At 11 m the noise alone puts half of the points more than 0.10 m off a sharp wall, so good fixes in the open part
    of the hall were rejected (33-47 % inliers, 50 % needed; replays of 2026-12-22). Near walls nothing changes."""
    if fix is None:
        return None
    L = np.asarray(L, dtype=np.float64)
    if len(L) == 0:
        return fix
    x, y, yaw = (float(v) for v in fix["pose"])
    c, s = math.cos(yaw), math.sin(yaw)
    with np.errstate(invalid="ignore"):
        ix = np.floor((c * L[:, 0] - s * L[:, 1] + x - float(m.origin[0])) / float(m.res))
        iy = np.floor((s * L[:, 0] + c * L[:, 1] + y - float(m.origin[1])) / float(m.res))
        ok = (ix >= 0) & (ix < m.nx) & (iy >= 0) & (iy < m.ny)
    tol = np.maximum(0.10, 2.0 * LIDAR_SIGMA_PER_M * np.hypot(L[ok, 0], L[ok, 1]))
    n = int((m.dist[iy[ok].astype(np.int64), ix[ok].astype(np.int64)] < tol).sum())
    fix["inl"] = max(float(fix["inl"]), n / float(len(L)))
    return fix


def _map_anchors(m, max_anchors=12, min_sep=2.8):
    """Search centres spread over the poses saved with the map (its centre without them)."""
    P = (m.extra or {}).get("poses")
    if P is not None and len(P) > 0:
        P = np.asarray(P, dtype=np.float64)
        if P.ndim == 2 and P.shape[1] >= 4:
            P = P[np.isfinite(P[:, 1:4]).all(axis=1), 1:4]
            if len(P) > 0:
                P = P[::max(1, len(P) // 120)]
                out = [tuple(float(v) for v in P[0])]
                d = np.hypot(P[:, 0] - out[0][0], P[:, 1] - out[0][1])
                while len(out) < max_anchors:
                    i = int(np.argmax(d))
                    if float(d[i]) < min_sep:
                        break
                    out.append(tuple(float(v) for v in P[i]))
                    d = np.minimum(d, np.hypot(P[:, 0] - out[-1][0], P[:, 1] - out[-1][1]))
                return out
    oy, ox = np.nonzero(m.occ)
    return [(float(m.origin[0] + (ox.mean() + 0.5) * m.res), float(m.origin[1] + (oy.mean() + 0.5) * m.res), 0.0)]


def _view_score(m, U, p):
    """How well place p explains the joined scan U: ICP may correct EKF drift (< 1 m, < 11 deg), not walk elsewhere."""
    from scan_loc import icp
    fx, q = icp(m, U, p), p
    if fx is not None and math.hypot(fx["pose"][0] - p[0], fx["pose"][1] - p[1]) < 1.0 and abs(wrap_pi(fx["pose"][2] - p[2])) < 0.2:
        q = tuple(float(v) for v in fx["pose"])
    mt = _sota_scan_metrics(m, U, q)
    return float(mt["chamfer_gm"]) - 0.5 * float(mt["polar_pierce"])


def _best_place(m, pyr, anchors, U, min_pts=24, starts=(), views=(), ek0=None, held=None, near=None, home=None, away=None):
    """Best place of the joined scan U in map m: dict(pose, score, margin, inl, med_res, conflict, n) or None.
    margin = lead over the best other place, so a hall that looks the same turned by 180 deg gives a small one.
    starts: map poses to try as well (where we think we are), so a new place has to beat them too.
    views: [(joined scan, EKF pose)] from other spots of this flight, with ek0 = EKF pose of U. The hall repeats itself: beyond
    the mapped part (> 9 m out in rec_20261209_103908) scan after scan fits a look-alike 5-14 m along the hall, and two that
    agree prove nothing. But the look-alike cannot explain the scans from near take-off. So the best places are scored on all
    views, and the winner must be the same. The margin over the next place on all views counts alone when a lock is held
    (held = its map <- EKF), else the better of the two margins. 15 flights on maps without them: time in a wrong place
    -46 %, in the right place +6 %, first lock as fast (2026-12-23).
    near: map (x, y, yaw) of the take-off spot of the flight that made the map. The result then has "near": the best place
    within START_M of it, with its lead over every place elsewhere, or None.
    home: (take-off spots (k, 2) in the map, EKF pose of this flight's take-off): only places that put the take-off at a spot (HOME_SPOT_*).
    away: list that gets True when none did although a place elsewhere fits well."""
    from scan_loc import bnb_search_batched, icp
    if len(U) < min_pts:
        return None
    Lc = U[::max(1, len(U) // 120)]
    found = []

    def try_seed(seed):
        fx = icp(m, U, seed)
        if fx is None or fx["rank"] != 3 or fx["n"] < min_pts:
            return
        p = tuple(float(v) for v in fx["pose"])
        if any(math.hypot(p[0] - q["pose"][0], p[1] - q["pose"][1]) < 0.30
               and abs(wrap_pi(p[2] - q["pose"][2])) < 0.15 for q in found):
            return
        mt = _sota_scan_metrics(m, U, p)
        found.append({"pose": p, "score": float(mt["chamfer_gm"]) - 0.5 * float(mt["polar_pierce"]),
                      "inl": float(mt["inl10"]), "inl_r": float(_range_aware_inliers(m, U, dict(pose=p, inl=0.0))["inl"]),
                      "med_res": float(mt["med_res"]),
                      "conflict": float(mt["polar_conflict"]), "n": int(fx["n"])})

    for sd in starts:
        try_seed(sd)
    if near is not None:
        for k in range(12):
            try_seed((near[0], near[1], wrap_pi(near[2] + k * math.pi / 6.0)))
    for anc in anchors:
        rb = bnb_search_batched(
            pyr, Lc, anc, xy=2.4, yaw_deg=180.0, ang_step_deg=6.0, h_leaf=2, h_root=4, min_score_frac=0.30,
            return_topk=4, topk_margin=0.85, nms_xy=0.45, nms_yaw_deg=15.0,
        )
        if rb is None or not rb["matched"]:
            continue
        for seed in rb.get("topk_poses", (tuple(rb["pose"]),)):
            try_seed(seed)
    if home is not None:
        if math.hypot(ek0[0] - home[1][0], ek0[1] - home[1][1]) <= START_REACH_M:
            for q in home[0]:
                for k in range(12):
                    try_seed((q[0], q[1], wrap_pi(k * math.pi / 6.0)))
        fits = any(q["score"] >= HOME_MIN_SCORE and q["inl_r"] >= HOME_MIN_INL and q["conflict"] <= HOME_MAX_CONFLICT for q in found)
        found = [q for q in found if _from_home(q["pose"], ek0, *home)]
        if away is not None and fits and not any(q["score"] >= HOME_MIN_SCORE for q in found):
            away.append(True)
    if not found:
        return None
    found.sort(key=lambda q: -q["score"])
    best = found[0]
    other = [q["score"] for q in found[1:]
             if math.hypot(best["pose"][0] - q["pose"][0], best["pose"][1] - q["pose"][1]) > 1.0
             or abs(wrap_pi(best["pose"][2] - q["pose"][2])) > 0.35]
    best["margin"] = best["score"] - max(other + [0.0])
    by_start = None
    if near is not None:
        close = [q for q in found if math.hypot(q["pose"][0] - near[0], q["pose"][1] - near[1]) < START_M]
        if close:
            by_start = dict(close[0])
            by_start["margin"] = by_start["score"] - max([0.0] + [
                q["score"] for q in found if math.hypot(q["pose"][0] - by_start["pose"][0], q["pose"][1] - by_start["pose"][1]) > 1.0
                or abs(wrap_pi(q["pose"][2] - by_start["pose"][2])) > 0.35])
    if views and ek0 is not None:
        tops = []
        for q in found:
            if all(math.hypot(q["pose"][0] - k[1][0], q["pose"][1] - k[1][1]) > 1.0
                   or abs(wrap_pi(q["pose"][2] - k[1][2])) > 0.35 for k in tops):
                tops.append((q["score"], q["pose"]))
            if len(tops) >= 6:
                break
        if held is not None:
            hp = _se2_mul(tuple(held), ek0)
            if not any(math.hypot(k[1][0] - hp[0], k[1][1] - hp[1]) < 1.0 and abs(wrap_pi(k[1][2] - hp[2])) < 0.35 for k in tops):
                tops.append((_view_score(m, U, hp), hp))
        joint = []
        for sc, p in tops:
            T = _se2_mul(p, _se2_inv(ek0))
            vs = [_view_score(m, V, _se2_mul(T, tuple(ekv))) for V, ekv in views]
            joint.append((float(np.mean([sc] + vs)), p, float(np.mean(vs)), vs[0]))
        joint.sort(key=lambda k: -k[0])
        mj = joint[0][0] - (joint[1][0] if len(joint) > 1 else 0.0)
        if (math.hypot(joint[0][1][0] - best["pose"][0], joint[0][1][1] - best["pose"][1]) > 1.0
                or abs(wrap_pi(joint[0][1][2] - best["pose"][2])) > 0.35
                or min(joint[0][2], joint[0][3]) < MATCH_VIEW_MIN):
            mj = best["margin"] = 0.0
        best["margin"] = mj if held is not None else max(best["margin"], mj)
        if by_start is not None:                   # the same question to the place at the taught take-off spot
            T = _se2_mul(by_start["pose"], _se2_inv(ek0))
            vs = [_view_score(m, V, _se2_mul(T, tuple(ekv))) for V, ekv in views]
            if min(float(np.mean(vs)), vs[0]) < MATCH_VIEW_MIN:
                by_start = None
    fx = icp(m, U, best["pose"], kernel="gm")  # points on unmapped ground pull less with this kernel
    if fx is not None and fx["rank"] == 3 and math.hypot(fx["pose"][0] - best["pose"][0], fx["pose"][1] - best["pose"][1]) < 0.3:
        best["pose"] = tuple(float(v) for v in fx["pose"])
    best["near"] = by_start
    return best


def _home_spots(m):
    """Take-off spots (k, 2) named in the map file, or None."""
    q = (m.extra or {}).get("start")
    if q is None:
        return None
    q = np.asarray(q, dtype=np.float64)
    if q.size < 2 or q.ndim > 2:
        return None
    q = np.atleast_2d(q)[:, :2]
    return q if q.shape[1] == 2 and np.all(np.isfinite(q)) else None


def _from_home(pose, ek0, spots, start_ek):
    """Would this flight have taken off from one of the spots, if the drone is at map pose `pose` where the EKF says ek0?"""
    s = _se2_mul(_se2_mul(tuple(pose), _se2_inv(tuple(ek0))), tuple(start_ek))
    way = math.hypot(ek0[0] - start_ek[0], ek0[1] - start_ek[1])
    return float(np.min(np.hypot(spots[:, 0] - s[0], spots[:, 1] - s[1]))) <= HOME_SPOT_M + HOME_SPOT_PER_M * way


def _start_pose(m):
    """Map pose of the first scan of the flight that made this map, or None for a map from several flights."""
    ex = m.extra or {}
    P = ex.get("poses")
    if int(np.asarray(ex.get("n_sessions", 1))) >= 2 or P is None or np.ndim(P) != 2 or len(P) == 0 or np.shape(P)[1] < 4:
        return None
    p = tuple(float(v) for v in P[0][1:4])
    return p if all(math.isfinite(v) for v in p) else None


def _worker_match_candidates(map_paths, scans_body, ekf_poses, min_inl=0.60, min_pts=24,
                             max_res_m=0.055, min_agree=3, prior_hyps=None, held=None, views=(), start_ek=None, home_ek=None):
    """Find which saved map we are in and where, off-GIL. The scans are cut into two halves, each joined with the EKF's
    motion and searched over the whole map (_best_place). A map matches when a half scores >= MATCH_MIN_SCORE with
    MATCH_MIN_MARGIN over every other place, and another half, or a try before it (prior_hyps: {path: [map <- EKF, ...]}),
    says the same place. When several maps match, the fuller one wins (_fuller_map_wins): flight #13 took a
    581-cell map over the 4892-cell hall map and lost lidar position beyond ~4 m from home.
    views: scans remembered from other spots of this flight (_best_place).
    held: map <- EKF transform in use now, when checking a lock: another place must beat it by the margin as well.
    start_ek: EKF pose of this flight's first scan. On a map from one flight, a place near that flight's own take-off spot needs less (START_*).
    home_ek: the same pose, for maps that name their take-off spots (HOME_*). None = that rule is off.
    min_inl: a value above MATCH_MIN_INL asks for that share of points on walls. max_res_m, min_agree: kept for
    callers of the per-scan rule used until 2026-12-22; no effect."""
    from scan_loc import GridMap, bnb_pyramid, map_rmax

    t0 = time.time()
    hyps = {k: list(v) for k, v in (prior_hyps or {}).items()}
    fail = {"matched": False, "candidates_checked": 0, "hyps": hyps}
    scans, ekfs = [], []
    for L, ek in zip(scans_body, ekf_poses):
        L = np.asarray(L, dtype=np.float64)
        if len(L) and all(math.isfinite(float(v)) for v in ek[:3]):
            scans.append(L)
            ekfs.append(tuple(float(v) for v in ek[:3]))
    if not scans or not map_paths:
        return dict(fail, elapsed=time.time() - t0)
    h = (len(scans) + 1) // 2
    halves = [(_probe_union(scans[a:b], ekfs[a:b]), ekfs[a]) for a, b in ((0, h), (h, len(scans))) if b > a]
    occ_n, any_spots = {}, False
    for path in map_paths:
        try:
            with np.load(path, allow_pickle=False) as z:
                occ_n[path] = int(z["occ"].sum())
                any_spots = any_spots or "start" in z.files
        except Exception:  # noqa: BLE001
            occ_n[path] = 0

    best_win, checked, away = None, 0, []
    for path in sorted(map_paths, key=lambda q: -occ_n[q]):  # fullest first: once it matches, small maps are skipped
        if occ_n[path] < 40 or (best_win is not None and best_win[1]["map_occ"] >= MAP_COVER_RATIO * occ_n[path]):
            continue
        try:
            m = GridMap.load(path, precompute_tables=False)
        except Exception:  # noqa: BLE001
            continue
        if m.nx == 0 or m.ny == 0:
            continue
        checked += 1
        pyr, anchors = bnb_pyramid(m, sigma=0.22, max_depth=4), _map_anchors(m)
        known = [(tuple(T), None) for T in hyps.get(path, ())]  # (map <- EKF, _best_place result)
        win = None
        p0 = _start_pose(m) if start_ek is not None and held is None else None
        spots = _home_spots(m) if home_ek is not None else None
        home = None if spots is None else (spots, tuple(home_ek))
        # a map from one flight names no spots, but its own take-off is known: far from there it is the same look-alike trap
        own = _start_pose(m) if home is None and home_ek is not None and any_spots else None
        for U, ek0 in halves:
            near = p0 if p0 is not None and math.hypot(ek0[0] - start_ek[0], ek0[1] - start_ek[1]) <= START_REACH_M else None
            far = [(np.asarray(V, dtype=np.float64), ekv) for V, ekv in views
                   if math.hypot(ekv[0] - ek0[0], ekv[1] - ek0[1]) >= 0.5 * MATCH_VIEW_GAP_M]
            r = _best_place(m, pyr, anchors, U, min_pts, () if held is None else (_se2_mul(tuple(held), ek0),),
                            views=far, ek0=ek0, held=held, near=near, home=home, away=away)
            c = r.get("near") if r is not None else None
            if home is not None:
                if (r is None or r["score"] < HOME_MIN_SCORE or r["margin"] < HOME_MIN_MARGIN
                        or r["inl_r"] < HOME_MIN_INL or r["conflict"] > HOME_MAX_CONFLICT):
                    continue
                c = None
            if (c is not None and c["score"] >= START_MIN_SCORE and c["margin"] >= MATCH_MIN_MARGIN
                    and c["inl_r"] >= START_MIN_INL and c["conflict"] <= START_MAX_CONFLICT):
                r = c
            elif home is None and (r is None or r["score"] < MATCH_MIN_SCORE or r["margin"] < MATCH_MIN_MARGIN
                    or r["conflict"] > MATCH_MAX_CONFLICT or r["inl_r"] < (0.40 if r["conflict"] <= 0.15 and min_inl <= MATCH_MIN_INL else max(min_inl, MATCH_MIN_INL))):
                continue
            if own is not None and not _from_home(r["pose"], ek0, np.array([own[:2]]), tuple(home_ek)):
                away.append(path)
                continue
            T = _se2_mul(r["pose"], _se2_inv(ek0))
            agree = [q for q in known if _same_place(q[0], T, ek0)]
            known.append((T, r))
            if agree:
                win = (r, T, len(agree) + 1)
        hyps[path] = [q[0] for q in known][-6:]
        if win is None:
            continue
        r, T_win, n_agree = win
        if best_win is not None and not _fuller_map_wins(occ_n[path], r["inl"], r["score"], best_win[1]["map_occ"],
                                                         best_win[1]["match_score"], best_win[0]):
            continue
        rm = float(map_rmax(m))
        ex_out = {"rmax": np.array(rm)}
        poses_ex = (m.extra or {}).get("poses")
        if poses_ex is not None and len(poses_ex) > 0:
            ex_out["poses"] = np.asarray(poses_ex, dtype=np.float64)
        ex_out["n_sessions"] = np.array((m.extra or {}).get("n_sessions", 1))
        pl = _grid_to_payload(m, _thick_wall_tables_of(m), time.time() - t0, extra=ex_out)
        pl.update({
            "matched": True, "by_spot": home is not None, "path": path, "pose0": list(_se2_mul(T_win, ekfs[0])), "ekf0": list(ekfs[0]),
            "match_score": round(r["inl"], 3), "sota_score": round(r["score"], 3), "margin": round(r["margin"], 3),
            "mean_res_m": round(r["med_res"], 4), "mean_polar_conflict": round(r["conflict"], 3),
            "n_agree": n_agree, "map_occ": occ_n[path], "rmax": rm, "n_pts": r["n"],
        })
        best_win = (r["score"], pl)
    if best_win is None:
        return dict(fail, candidates_checked=checked, elapsed=time.time() - t0, away=len(away) >= 2)
    res_pl = best_win[1]
    res_pl["hyps"] = hyps
    res_pl["candidates_checked"] = checked
    res_pl["fuller_paths"] = [p for p in map_paths if occ_n.get(p, 0) >= MAP_COVER_RATIO * res_pl["map_occ"]]
    res_pl["elapsed"] = time.time() - t0
    return res_pl


def _worker_extend_grid(old_pts_f32, new_pts_f32, poses_f64, res, min_hits, save_path, orig_occ_count,
                        rmax=11.5, old_origin=None, max_occ=8000):
    """Off-GIL online map extension: preserves 100% of existing occupied cells (with grid-lattice origin
    snapping so half-cell shifts never merge adjacent cells), merges new strongly-locked scans, validates
    cell-count & grid-bounds sanity checks, and writes atomically to save_path."""
    from scan_loc import GridMap, _thick_wall_tables

    t0 = time.time()
    old_p = np.asarray(old_pts_f32, dtype=np.float32)
    new_p = np.asarray(new_pts_f32, dtype=np.float32)
    if len(new_p) == 0:
        return {"ok": False, "reason": "no_new_points"}
    # Repeat existing occupied cell points min_hits times so 100% of prior map cells survive GridMap.build
    if len(old_p) > 0:
        old_rep = np.repeat(old_p, int(max(1, min_hits)), axis=0)
        pts_all = np.concatenate([old_rep, new_p], axis=0)
    else:
        pts_all = new_p
    fin = np.isfinite(pts_all).all(axis=1)
    pts_all = pts_all[fin]
    if len(pts_all) < 16:
        return {"ok": False, "reason": "too_few_finite_points"}
    # Guard bounds BEFORE allocating GridMap arrays (prevents outlier memory blowup on Nano)
    lo = pts_all.min(0)
    hi = pts_all.max(0)
    est_nx = int(math.ceil((float(hi[0] - lo[0]) + 4.0) / float(res)))
    est_ny = int(math.ceil((float(hi[1] - lo[1]) + 4.0) / float(res)))
    if est_nx > 2400 or est_ny > 2400:
        return {"ok": False, "reason": "bounds_exceeded_%dx%d" % (est_nx, est_ny)}

    # Align GridMap.build origin to old_origin lattice via a 1-hit sentinel (< min_hits=2 -> never occupied)
    pts_build = pts_all.astype(float)
    if int(min_hits) >= 2:
        r_f = float(res)
        if old_origin is not None:
            oo = np.asarray(old_origin, dtype=float).reshape(2)
            lo_snap = oo + np.floor((lo.astype(float) - oo) / r_f) * r_f
        else:
            lo_snap = np.floor(lo.astype(float) / r_f) * r_f
        # Always shift 1 full lattice cell strictly below lo on BOTH axes so the sentinel can NEVER share a
        # grid cell with any 1-hit corner point in pts_all (prevents baking a phantom occupied wall cell).
        lo_snap = lo_snap - r_f
        pts_build = np.vstack([pts_build, lo_snap.reshape(1, 2)])

    g = GridMap.build(pts_build, res=float(res), min_hits=int(min_hits))
    occ_new = int(g.occ.sum())
    orig_occ = int(max(0, orig_occ_count))
    max_occ_i = int(max_occ) if max_occ is not None else 0
    if orig_occ > 0:
        if occ_new < int(0.95 * orig_occ):
            return {"ok": False, "reason": "occ_shrunk_%d_vs_%d" % (occ_new, orig_occ)}
        if occ_new <= orig_occ:
            return {"ok": False, "reason": "no_new_occ_%d_vs_%d" % (occ_new, orig_occ)}
        if occ_new > orig_occ + max(6000, 4 * orig_occ):
            return {"ok": False, "reason": "occ_exploded_%d_vs_%d" % (occ_new, orig_occ)}
    if max_occ_i > 0 and occ_new > max_occ_i:
        return {"ok": False, "reason": "max_occ_exceeded_%d_vs_%d" % (occ_new, max_occ_i)}

    tw = _thick_wall_tables(g)
    save_note = ""
    if save_path:
        save_note = _atomic_save_grid(g, save_path, poses=poses_f64, rmax=rmax)
    ex = {"rmax": np.array(float(rmax))}
    if poses_f64 is not None and len(poses_f64) > 0:
        ex["poses"] = np.asarray(poses_f64, dtype=float)
    pl = _grid_to_payload(g, tw, time.time() - t0, save_note=save_note, extra=ex)
    pl["ok"] = True
    pl["occ_count"] = occ_new
    return pl


def _self_map_worker_main(conn):
    """Separate low-priority process for SelfMap builds, Auto-Map matching, online extension & atomic .npz saves
    (zero GIL contention with EV tick). Forked BEFORE rclpy.init() so no CycloneDDS threads exist at fork time;
    pre-imports cv2 + scan_loc once at startup so Build #1 never stalls EV publishing (eliminates the 967-2014 ms
    Build #1 EV freeze seen in log0, sess229, log13, and log17)."""
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        import cv2  # noqa: F401
    except ImportError:
        pass
    try:
        from scan_loc import GridMap, _thick_wall_tables
    except Exception as e:  # noqa: BLE001
        try:
            conn.send(("boot_err", repr(e)))
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        conn.send(("ready", None))
    except Exception:  # noqa: BLE001
        return
    while True:
        try:
            req = conn.recv()
        except (EOFError, OSError):
            break
        if req is None:
            break
        try:
            # Support both tagged ("build"|"match"|"extend", args) and legacy 5-tuple build requests
            if isinstance(req, tuple) and len(req) == 2 and isinstance(req[0], str):
                op, args = req
            else:
                op, args = "build", req

            if op == "build":
                pts_f32, poses_f64, res, min_hits, save_path = args
                t0 = time.time()
                g = GridMap.build(pts_f32.astype(float), res=res, min_hits=min_hits)
                tw = _thick_wall_tables(g)
                save_note = ""
                if save_path:
                    try:
                        save_note = _atomic_save_grid(g, save_path, poses=poses_f64, rmax=11.5)
                    except Exception as se:  # noqa: BLE001
                        save_note = ", save failed %r" % se
                elapsed = time.time() - t0
                ex = {"poses": poses_f64, "rmax": np.array(11.5)}
                conn.send(("ok", _grid_to_payload(g, tw, elapsed, save_note=save_note, extra=ex)))
            elif op == "match":
                res_pl = _worker_match_candidates(*args)
                conn.send(("ok", res_pl))
            elif op == "extend":
                res_pl = _worker_extend_grid(*args)
                conn.send(("ok", res_pl))
            else:
                conn.send(("err", "unknown_op:%s" % op))
        except Exception as e:  # noqa: BLE001
            try:
                conn.send(("err", repr(e)))
            except Exception:  # noqa: BLE001
                break


class _SelfMapWorker(object):
    """Pre-rclpy background process handle for off-GIL SelfMap / Auto-Map operations (Python 3.6-safe)."""

    def __init__(self):
        self._pconn, cconn = multiprocessing.Pipe()
        self._proc = multiprocessing.Process(target=_self_map_worker_main, args=(cconn,), daemon=True)
        self._proc.start()
        cconn.close()
        self._lock = threading.Lock()
        self._ready = False
        if self._pconn.poll(15.0):
            try:
                tag, _ = self._pconn.recv()
                self._ready = (tag == "ready")
            except (EOFError, OSError):
                self._ready = False

    def alive(self):
        return bool(self._ready and self._proc is not None and self._proc.is_alive())

    def _terminate_and_reap(self):
        self._ready = False
        try:
            if self._proc is not None and self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
                if self._proc.is_alive() and self._proc.pid:
                    try:
                        os.kill(self._proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    self._proc.join(timeout=0.5)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._pconn.close()
        except OSError:
            pass

    def _call(self, op, args, timeout=30.0):
        with self._lock:
            if not self.alive():
                raise RuntimeError("self-map worker not alive")
            self._pconn.send((op, args))
            if not self._pconn.poll(timeout):
                # Invalidate & reap timed-out worker so its late reply can NEVER desync or deadlock future RPCs
                self._terminate_and_reap()
                raise RuntimeError("self-map worker timeout (%s) after %.1f s" % (op, timeout))
            tag, res_obj = self._pconn.recv()
            if tag != "ok":
                raise RuntimeError("self-map worker error (%s): %s" % (op, res_obj))
            return res_obj

    def build_grid(self, pts_f32, poses_f64, res=0.05, min_hits=2, save_path=None, timeout=30.0):
        """Run GridMap.build + _thick_wall_tables + optional atomic save off-GIL. Returns (g, elapsed, save_note)."""
        res_obj = self._call("build", (pts_f32, poses_f64, float(res), int(min_hits), save_path), timeout=timeout)
        g = _payload_to_grid(res_obj, poses_f64=poses_f64)
        return g, float(res_obj["elapsed"]), str(res_obj["save_note"])

    def match_candidates(self, map_paths, scans_body, ekf_poses, min_inl=0.60, min_pts=24,
                         max_res_m=0.055, min_agree=3, timeout=45.0, prior_hyps=None, held=None, views=(),
                         start_ek=None, home_ek=None):
        """Off-GIL multi-orientation search + multi-scan consensus across saved candidate maps."""
        res_obj = self._call(
            "match",
            (list(map_paths), [np.asarray(s, dtype=np.float32) for s in scans_body],
             np.asarray(ekf_poses, dtype=np.float64), float(min_inl), int(min_pts),
             float(max_res_m), int(min_agree), prior_hyps, held, list(views), start_ek, home_ek),
            timeout=timeout,
        )
        if not res_obj.get("matched"):
            return res_obj, None
        g = _payload_to_grid(res_obj)
        return res_obj, g

    def extend_grid(self, old_pts_f32, new_pts_f32, poses_f64, res=0.05, min_hits=3,
                    save_path=None, orig_occ_count=0, rmax=11.5, old_origin=None, max_occ=8000, timeout=30.0):
        """Off-GIL online map extension + sanity checks + atomic save."""
        oo = np.asarray(old_origin, dtype=np.float64) if old_origin is not None else None
        res_obj = self._call(
            "extend",
            (np.asarray(old_pts_f32, dtype=np.float32), np.asarray(new_pts_f32, dtype=np.float32),
             np.asarray(poses_f64, dtype=np.float64) if poses_f64 is not None else np.zeros((0, 4)),
             float(res), int(min_hits), save_path, int(orig_occ_count), float(rmax), oo, int(max_occ)),
            timeout=timeout,
        )
        if not res_obj.get("ok"):
            return res_obj, None
        g = _payload_to_grid(res_obj, poses_f64=poses_f64)
        return res_obj, g

    def close(self):
        try:
            if self._proc is not None and self._proc.is_alive():
                try:
                    self._pconn.send(None)
                except OSError:
                    pass
                self._proc.join(timeout=1.5)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=1.0)
                    if self._proc.is_alive() and self._proc.pid:
                        try:
                            os.kill(self._proc.pid, signal.SIGKILL)
                        except OSError:
                            pass
                        self._proc.join(timeout=0.5)
        finally:
            try:
                self._pconn.close()
            except OSError:
                pass
            self._ready = False


def parse_esc_status(msg, bat_v=None):
    """Extract per-motor ESC temperatures, EDT voltages, RPMs, online mask, and max temp from px4_msgs EscStatus.
    Supports both PX4 v1.17 (EscReport[8]) and v1.18 (EscReport[12]) layouts. Cross-checks esc_voltage against
    FC battery_status.voltage_v (bat_v): in log13 (2026-12-15), AM32 2.22 EDT voltage drifted +38..+41 %
    (16.5 -> 21.0 V on a discharging 14.7 V 4S pack, corr=0.77-0.86 with reported temp), flagging ADC/VREF
    drift (edt_suspect=True) so console/safety gates never raise false red thermal alarms."""
    escs = getattr(msg, "esc", None) or []
    esc_count = int(getattr(msg, "esc_count", 0) or 0)
    online = int(getattr(msg, "esc_online_flags", 0) or 0)
    n = min(max(esc_count, 4), len(escs))
    temps = []
    volts = []
    rpms = []
    fails = []
    max_c = None
    max_idx = None
    edt_suspect = False
    edt_ratio_max = None
    bv_ok = (bat_v is not None and math.isfinite(float(bat_v)) and float(bat_v) > 5.0)
    bv = float(bat_v) if bv_ok else None
    for i in range(n):
        e = escs[i]
        is_on = bool(online & (1 << i)) if online else True
        t_raw = getattr(e, "esc_temperature", float("nan"))
        try:
            tf = float(t_raw)
        except (TypeError, ValueError):
            tf = float("nan")
        t_ok = is_on and math.isfinite(tf) and (-20.0 < tf < 220.0) and (tf != 0.0 or online != 0)
        t_val = round(tf, 1) if t_ok else None
        temps.append(t_val)
        if t_val is not None and (max_c is None or t_val > max_c):
            max_c = t_val
            max_idx = i + 1
        v_raw = getattr(e, "esc_voltage", float("nan"))
        try:
            vf = float(v_raw)
        except (TypeError, ValueError):
            vf = float("nan")
        v_ok = is_on and math.isfinite(vf) and (0.5 < vf < 100.0)
        v_val = round(vf, 2) if v_ok else None
        volts.append(v_val)
        if v_val is not None and bv is not None:
            ratio = v_val / bv
            if edt_ratio_max is None or abs(ratio - 1.0) > abs(edt_ratio_max - 1.0):
                edt_ratio_max = round(ratio, 3)
            if abs(v_val - bv) > 1.5 or abs(ratio - 1.0) > 0.10:
                edt_suspect = True
        try:
            rpms.append(int(getattr(e, "esc_rpm", 0) or 0))
        except (TypeError, ValueError):
            rpms.append(0)
        try:
            fmask = int(getattr(e, "failures", 0) or 0)
        except (TypeError, ValueError):
            fmask = 0
        if fmask:
            fails.append((i + 1, fmask))
    if max_c is None:
        warn = "none"
    elif edt_suspect:
        warn = "suspect"
    elif max_c >= 100.0:
        warn = "crit"
    elif max_c >= 90.0:
        warn = "warn"
    else:
        warn = "ok"
    return {
        "count": esc_count or n,
        "online": online,
        "temps_c": temps,
        "volts_v": volts,
        "rpms": rpms,
        "max_c": max_c,
        "max_idx": max_idx,
        "edt_suspect": edt_suspect,
        "edt_v_ratio": edt_ratio_max,
        "warn": warn,
        "failures": fails,
    }


def smooth_battery_current(prev_filt, cur_raw, dt, tau=1.0):
    """Unbiased 1st-order EMA for noisy battery_status.current_a (log17: BAT1_I_FILT=0 swung -2.7..+58 A,
    std 12.8 A around true 20.3 A). Works both disarmed and armed (unlike PX4 current_average_a, which stays
    pinned to BAT_AVRG_CURRENT=22.5 A while disarmed)."""
    if cur_raw is None:
        return prev_filt
    try:
        x = float(cur_raw)
    except (TypeError, ValueError):
        return prev_filt
    if not math.isfinite(x):
        return prev_filt
    if (prev_filt is None or not math.isfinite(prev_filt) or dt is None
            or not math.isfinite(float(dt)) or dt <= 0.0 or dt > 5.0
            or not math.isfinite(float(tau)) or float(tau) < 0.0):
        return x
    a = float(dt) / (float(tau) + float(dt))
    return float(prev_filt) + a * (x - float(prev_filt))


class FloorHold(object):
    """Height over the floor for the belly velocity while the rangefinder sees nothing: the last floor level and PX4's own z.

    Without it one sensor takes three down: no range -> no belly velocity -> no speed for the lidar odometry -> no position,
    and PX4 leaves Offboard (SITL 2026-12-23, 25 s without a range). An unseen 0.3 m step makes the speed 20 % wrong at 1.5 m,
    and the barometer alone puts the height off by 8 % at the median, 22 % at the 90th percentile after 29 s (503 windows of 44
    flights); hence the time limit. Landing and crash logic never see this height."""

    def __init__(self, hold_s=30.0, h_min=0.5, h_max=6.0):
        self.hold_s, self.h_min, self.h_max = float(hold_s), float(h_min), float(h_max)
        self.floors = collections.deque(maxlen=60)   # (t, floor z in NED), about the last second
        self.last = None                 # (t, z)
        self.held = False

    def __call__(self, t, z, vz, dist, valid):
        """-> (height, valid)"""
        self.held = False
        if not math.isfinite(z):
            self.last = None
            return dist, valid
        if self.last is not None:
            dt = t - self.last[0]
            if not 0.0 <= dt <= 1.0:
                self.floors.clear()
            else:
                jump = z - self.last[1] - (vz * dt if math.isfinite(vz) else 0.0)
                if abs(jump) > 0.15:     # PX4 reset its height (it changes the reference when the range goes): the floor did not move
                    self.floors = collections.deque(((a, b + jump) for a, b in self.floors), maxlen=self.floors.maxlen)
        self.last = (t, z)
        if valid and math.isfinite(dist):
            self.floors.append((t, z + dist))
            return dist, True
        if not self.floors or t - self.floors[-1][0] > self.hold_s:
            return dist, False
        f = sorted(b for _, b in self.floors)
        h = f[len(f) // 2] - z
        if len(f) < 10 or not self.h_min <= h <= self.h_max:
            return dist, False
        self.held = True
        return h, True


def eval_land_state(st, fcs, sup_, now_w=None):
    """-> (landing hold, belly ground gate, zero velocity).
    Hold = armed and (Land mode below 0.5 m, ground contact / landed below 0.5 m after airborne,
    or tipped-over / inverted crash on floor: airborne + (HAGL < 0.25 m + tilt >= 28 deg, or tilt >= 75 deg
    when inverted ceiling rangefinder reads high as in log25, or dist_bottom_valid=0 with EKF hagl < 0.25 m
    as in log80)). Latches crashed in st until upright recovery or disarm -> parked.
    Parked (log146): hold stays on across disarm while HAGL < 0.25 m (or inverted) until lifted upright (>= 0.25 m)."""
    w = time.monotonic() if now_w is None else float(now_w)
    stt = fcs.get("status") or {}
    lnd = fcs.get("land") or {}
    stt_t = stt.get("_m") if (now_w is None and "_m" in stt) else stt.get("_t", 0.0)
    lnd_t = lnd.get("_m") if (now_w is None and "_m" in lnd) else lnd.get("_t", 0.0)
    stt_age = w - float(stt_t)
    lnd_age = w - float(lnd_t)
    stt_fresh = (("_m" in stt) or ("_t" in stt)) and (-0.5 <= stt_age < 3.0)
    lnd_fresh = (("_m" in lnd) or ("_t" in lnd)) and (-0.5 <= lnd_age < 3.0)
    armed = (stt.get("arming_state") == 2) and stt_fresh
    tilt_raw = getattr(sup_, "ekf_tilt_deg", 0.0)
    tilt = float(tilt_raw) if (tilt_raw is not None and math.isfinite(float(tilt_raw))) else 0.0
    inverted = tilt >= 75.0  # >75 deg tilt: downward rangefinder points at wall/ceiling (log25: 170.7 deg)
    h_rng = sup_.ekf_hagl if sup_.ekf_hagl_valid else float("nan")
    h_est = getattr(sup_, "ekf_hagl", float("nan"))
    h_est = float(h_est) if (h_est is not None and math.isfinite(float(h_est))) else float("nan")
    h = float("nan") if inverted else h_rng
    # Missing height or inverted ceiling reading NEVER ends a park or crash latch
    lifted = (not inverted) and math.isfinite(h) and h >= 0.25
    on_floor = inverted or (math.isfinite(h) and h < 0.25)
    if not armed:
        # Stale/clock-jumped status while last known arming_state==2 is NOT a disarm: never inject zero velocity
        # into an armed descending drone on a wall-clock jump or brief DDS status drop.
        if stt.get("arming_state") == 2 and not stt_fresh:
            hold_keep = bool(st.get("parked") or st.get("crashed"))
            return hold_keep, False, bool(st.get("crashed"))
        st["airborne"] = False
        if (st.get("hold_prev") or st.get("crashed")) and not lifted:
            st["parked"] = True
        st["crashed"] = False
        if lifted:
            st["parked"] = False
        park = bool(st.get("parked"))
        st["hold_prev"] = park
        return park, False, park
    if lnd.get("landed") is False and lnd_fresh:
        st["airborne"] = True
        st["parked"] = False
    if lifted:
        st["parked"] = False
        if tilt < 20.0:
            st["crashed"] = False
    low = (not inverted) and math.isfinite(h) and h < 0.5
    landing = stt.get("nav_state") == 18          # AUTO_LAND
    touched = st.get("airborne", False) and lnd_fresh and bool(lnd.get("ground_contact") or lnd.get("landed"))
    # Tipped-over / inverted crash latch (log0, log80 dist_bottom_valid=0, log25 inverted 170.7 deg):
    # if rangefinder invalidated at >=28 deg tilt, fall back to EKF height estimate h_est (<0.25 m = floor).
    h_floor = h if math.isfinite(h) else h_est
    on_floor_crash = inverted or (math.isfinite(h_floor) and h_floor < 0.25)
    crashed_now = bool(st.get("airborne", False) and (inverted or (on_floor_crash and tilt >= 28.0)))
    if crashed_now:
        st["crashed"] = True
    crashed = bool(st.get("crashed"))
    parked = bool(st.get("parked"))
    hold = (low and (landing or touched)) or crashed or parked
    # armed again while parked: hold the position but no zero velocity (a take-off can start any moment)
    zero = hold and ((touched and on_floor) or crashed)
    st["hold_prev"] = hold
    return hold, bool((low and h < 0.35) or crashed), zero


class SelfMap(object):
    """Lidar map built in flight, for places with no map made beforehand (--self-map, 2026-12-11).

    Collects levelled scans while the drone hovers steadily (HAGL >= min_hagl, speed <= max_speed, tilt <=
    max_tilt deg), placed with the EKF pose in the map convention scan_loc uses (FLU: x, -y, -yaw of NED).
    After `seconds` of such scans (>= min_scans) it builds a GridMap. Because the map is drawn in the EKF frame
    of that moment, the first lock lands where the EKF already is (no position step); after that, lidar fixes
    hold the drone to the takeoff area instead of letting VIO drift move it. The 2D lidar sees 360 deg, so the
    fixes do not care about heading: the point is spin-in-place, where VIO drops above ~15-20 deg/s.
    Offline check (log140 / rec_20261211_130008): a map from the first 20 s of hover (one heading) gave fixes on
    205 / 224 scans of a 360 deg turn; 60 s gave 224 / 224. If the drone never hovers that long, it builds from
    what it has after max_seconds (>= min_scans), else keeps collecting. Python 3.6, numpy only; the build
    itself is scan_loc.GridMap.build (scipy if present, else its numpy fallback, ~0.5 s laptop)."""

    def __init__(self, seconds=20.0, max_seconds=60.0, min_scans=60, max_speed=0.30, max_tilt=8.0, min_hagl=0.50,
                 grow_s=15.0, grow_min_inl=0.75, grow_min_scans=20):
        self.seconds, self.max_seconds, self.min_scans = float(seconds), float(max_seconds), int(min_scans)
        # growing: a map from one spot only matches well near that spot (log140: single scans 2-3 m away
        # matched with 0.6-0.7 inliers and 0.2-2 m scatter), so confident fixes add their scan at the fixed
        # pose and the map is rebuilt every grow_s, like scan_loc.py map --poses slam does offline.
        self.grow_s, self.grow_min_inl, self.grow_min_scans = float(grow_s), float(grow_min_inl), int(grow_min_scans)
        self.all_pts = []
        self.new_scans = 0
        self.t_built = None
        self.builds = 0
        self.max_speed, self.max_tilt, self.min_hagl = float(max_speed), float(max_tilt), float(min_hagl)
        self.pts, self.poses = [], []
        self.t_first = None
        self.t_seen = self.frame = None
        self.state = "collecting"  # -> building -> ready / failed
        self.info = ""

    def restart(self):
        """Forget everything and collect again."""
        self.pts, self.poses, self.all_pts = [], [], []
        self.new_scans, self.t_built, self.t_first = 0, None, None
        self.state, self.info = "collecting", ""

    def add(self, t, L, ek, frame=None):
        """L: (N, 2) levelled scan in the body-heading frame (FLU). ek: supervisor EKF tuple.
        frame: anything that changes when the EKF frame may have (arming, EKF reset): the scans so far are then dropped, as after 20 s
        without a scan. Scans of two flights in one map drew the room twice, and a scan fitted both copies (2026-12-24)."""
        if self.state != "collecting" or ek is None or len(L) < 16:
            return False
        if self.poses and (frame != self.frame or not -0.5 <= t - self.t_seen <= 20.0):
            self.restart()
        self.t_seen, self.frame = t, frame
        hagl = ek[9]
        speed = math.hypot(ek[3], ek[4])
        tilt = math.degrees(math.hypot(ek[6], ek[7]))
        if not (math.isfinite(hagl) and hagl >= self.min_hagl and speed <= self.max_speed and tilt <= self.max_tilt):
            return False
        mx, my, myaw = float(ek[0]), -float(ek[1]), -float(ek[8])
        c, s_ = math.cos(myaw), math.sin(myaw)
        W = np.stack([c * L[:, 0] - s_ * L[:, 1] + mx, s_ * L[:, 0] + c * L[:, 1] + my], 1)
        self.pts.append(W.astype(np.float32))
        self.poses.append((t, mx, my, myaw))
        if self.t_first is None:
            self.t_first = t
        return True

    def ready(self, t):
        if self.state != "collecting" or len(self.poses) < self.min_scans:
            return False
        span = self.poses[-1][0] - self.poses[0][0]
        return span >= self.seconds or (t - self.t_first) >= self.max_seconds

    def build(self, worker=None, save_path=None):
        from scan_loc import GridMap
        self.state = "building"
        t0 = time.time()
        pts_arr = np.concatenate(self.pts, 0)
        poses_arr = np.array(self.poses, float)
        save_note = ""
        try:
            if worker is not None and worker.alive():
                g, elapsed, save_note = worker.build_grid(pts_arr, poses_arr, res=0.05, min_hits=2,
                                                          save_path=save_path)
            else:
                g = GridMap.build(pts_arr.astype(float), res=0.05, min_hits=2)
                g.extra = {"poses": poses_arr, "rmax": np.array(11.5)}
                if save_path:
                    try:
                        save_note = _atomic_save_grid(g, save_path, poses=poses_arr, rmax=11.5)
                    except Exception as se:  # noqa: BLE001
                        save_note = ", save failed %r" % se
                elapsed = time.time() - t0
        except Exception as e:  # noqa: BLE001
            self.state, self.info = "failed", repr(e)
            return None
        self.state = "ready"
        self.builds += 1
        self.info = "%d scans over %.0f s, %dx%d cells, %d occupied, built in %.1f s%s" % (
            len(self.poses), self.poses[-1][0] - self.poses[0][0], g.nx, g.ny, int(g.occ.sum()), elapsed, save_note)
        self.all_pts.extend(self.pts)
        self.pts = []
        self.new_scans = 0
        return g

    def grow(self, t, L, pose_map, status, rank, inl):
        """Add a confidently matched scan at its map pose. Returns True when a rebuild is due."""
        if self.state != "ready" or self.grow_s <= 0 or status not in ("ok", "hover") or rank != 3 \
                or not math.isfinite(float(inl)) or inl < self.grow_min_inl or len(L) < 16:
            return False
        if not (math.isfinite(float(t)) and all(math.isfinite(float(v)) for v in pose_map[:3])):
            return False
        c, s_ = math.cos(pose_map[2]), math.sin(pose_map[2])
        self.all_pts.append(np.stack([c * L[:, 0] - s_ * L[:, 1] + pose_map[0],
                                      s_ * L[:, 0] + c * L[:, 1] + pose_map[1]], 1).astype(np.float32))
        self.poses.append((t, float(pose_map[0]), float(pose_map[1]), float(pose_map[2])))
        # Bound RAM & IPC pipe size on long --lidar-map none flights (4 GB Nano)
        if len(self.all_pts) > 1200:
            self.all_pts = self.all_pts[::2]
            self.poses = self.poses[::2]
        self.new_scans += 1
        if self.t_built is None or t < self.t_built - 0.5:
            self.t_built = t
        return self.new_scans >= self.grow_min_scans and (t - self.t_built) >= self.grow_s

    def rebuild(self, t, worker=None):
        from scan_loc import GridMap
        t0 = time.time()
        pts_arr = np.concatenate(self.all_pts, 0)
        poses_arr = np.array(self.poses, float)
        try:
            if worker is not None and worker.alive():
                g, elapsed, _ = worker.build_grid(pts_arr, poses_arr, res=0.05, min_hits=2, save_path=None)
            else:
                g = GridMap.build(pts_arr.astype(float), res=0.05, min_hits=2)
                g.extra = {"poses": poses_arr, "rmax": np.array(11.5)}
                elapsed = time.time() - t0
        except Exception as e:  # noqa: BLE001
            self.info = "rebuild failed %r" % e
            return None
        self.builds += 1
        self.new_scans = 0
        self.t_built = t
        self.info = "build %d: %d scans, %d occupied, %.1f s" % (self.builds, len(self.poses), int(g.occ.sum()), elapsed)
        return g

    def status(self):
        span = (self.poses[-1][0] - self.poses[0][0]) if self.poses else 0.0
        return {"state": self.state, "scans": len(self.poses), "span_s": round(span, 1), "builds": self.builds,
                "info": self.info}


class AutoMap(object):
    """Automatic lidar map selection, fallback SelfMap creation, and safe online map extension (2026-12-16).

    Modes:
      - 'auto': scan saved *.npz maps in map_dir (capped by recency/size), verify multi-scan EKF-motion
        consensus off-GIL via _SelfMapWorker; adopt matching map + extend online atomically when visiting new
        areas; if no map matches, fall back to building a fresh SelfMap saved as auto_map_YYYYMMDD_HHMMSS.npz
        in map_dir so the next flight in the same room locks onto it automatically.
      - 'manual': use the user-chosen .npz map as read-only reference.
      - 'none': skip saved-map search; build a fresh SelfMap if --self-map > 0, else VIO only.
    Python 3.6 compatible, zero main-thread blocking."""

    def __init__(self, mode="auto", map_dir="", manual_path="", max_candidates=5,
                 probe_scans=12, probe_dt=0.4, min_inl=0.60, min_pts=24, max_res_m=0.055, min_agree=3,
                 extend_period_s=8.0, extend_min_scans=8, extend_min_novel_pts=40, max_search_attempts=8,
                 max_ext_scans=120, probe_min_hagl=0.75, probe_max_vz=0.30,
                 extend_min_inl=0.55, extend_min_lxy0=12.0, extend_min_hits=3, max_occ=8000,
                 extend_min_new_cells=None, retry_gap_s=1.0, search_hold_s=30.0, fuller_wait_s=12.0):
        self.mode = str(mode)
        self.map_dir = str(map_dir or "")
        self.max_candidates = int(max_candidates)
        self.probe_scans = int(probe_scans)
        self.probe_dt = float(probe_dt)
        self.min_inl = float(min_inl)
        self.extend_min_inl = float(extend_min_inl)
        self.extend_min_lxy0 = float(extend_min_lxy0)
        self.extend_min_hits = int(max(1, extend_min_hits))
        self.max_occ = int(max(0, max_occ))
        self.min_pts = int(min_pts)
        self.max_res_m = float(max_res_m)
        self.min_agree = int(min_agree)
        self.extend_period_s = float(extend_period_s)
        self.extend_min_scans = int(extend_min_scans)
        self.extend_min_novel_pts = int(extend_min_novel_pts)
        self.extend_min_new_cells = (
            int(max(1, extend_min_new_cells)) if extend_min_new_cells is not None
            else max(2, int(self.extend_min_novel_pts // 6))
        )
        # 2026-12-22: one try locks the hall map only ~60 % of the time just after take-off, so try up to 8 times,
        # retry_gap_s + 4 new scans apart, and keep the fresh self-map waiting until the tries or search_hold_s
        # (from the first try) are used up. Before: 2 tries, 10 s or 1.5 m apart.
        self.max_search_attempts = int(max_search_attempts)
        self.retry_gap_s = float(retry_gap_s)
        self.search_hold_s = float(search_hold_s)
        # A small map matched but a much fuller saved map did not: keep the match aside and try the fuller map(s) alone
        # until the tries or fuller_wait_s run out, then take the small map. Position holds on VIO meanwhile.
        self.fuller_wait_s = float(fuller_wait_s)
        self._pending = None  # (res_obj, gmap)
        self._first_search_t = None
        self._hyps = {}       # {path: [map <- EKF, ...]} good single windows of earlier tries, waiting for a second one
        # Lock check (2026-12-22). A wrong first lock looks fine in hover; over a whole flight the right one explained
        # 38-97 % of the scans, wrong ones 0-6 %. So the active map is searched again after a lock: every
        # check_new_s until one check agrees at least confirm_move_m away from where it locked, then only when
        # most scans stopped matching. Until confirmed, nothing is written into the saved map.
        self.lock_pending = False
        self.check_new_s = 5.0
        self.check_lost_s = 10.0
        self.confirm_move_m = 1.5
        self._lock_xy = None
        # Saved maps with much more wall than the one in use. Flight #14 (2026-12-23) took a 1370-cell map at take-off,
        # 180 deg wrong, because the hall map did not match there, and never tried the hall map again. So every second
        # check now searches these instead, and a match (same rule as at take-off) replaces the map in use.
        self._fuller, self._up_hyps = [], {}
        self.frozen = False
        self._ok_hist = collections.deque(maxlen=50)  # last ~8 s of scans: 1 = matched the map
        self._disagree_T = None
        self.checks = 0
        self.max_ext_scans = int(max(extend_min_scans, max_ext_scans))
        self.probe_min_hagl = float(probe_min_hagl)
        self.probe_max_vz = float(probe_max_vz)

        self.candidates = discover_candidate_maps(self.map_dir, max_candidates=self.max_candidates) \
            if self.mode == "auto" else []
        self.candidates_checked = 0
        self.match_score = None
        self.updates = 0
        self.active_map_path = manual_path if self.mode == "manual" else ""
        self.active_map = os.path.basename(self.active_map_path) if self.active_map_path else None
        self.info = ""

        # Probe buffer for candidate matching
        self._probes = []        # list of (t, L_f32, (mx, my, myaw))
        self._views = []         # [(joined scan, EKF pose)] from spots of this flight >= MATCH_VIEW_GAP_M apart
        self._view_ref = None    # (t, EKF pose) of the last probe
        self._probe_frame = None  # its EKF frame
        self.start_known = True  # False while this program was started in the air
        self.by_spot = False     # the lock in use had to fit a take-off spot
        self.away = False        # the last search fits the map only where no flight takes off (HOME_*): the console says so
        self._home_ek = None     # the same for the take-off spots named in the map (HOME_*): kept over a gap in the scans
        self._start_ek = None    # EKF pose of the first probe, near take-off; gone for good once the EKF frame changed
        self._last_probe_t = -1e18
        self._last_search_t = -1e18
        self._search_attempts = 0
        self.searching_bg = False
        self.map_to_ekf_hint = None  # (pose0_map, ekf0_map) for immediate local ICP lock after adopt

        # Online map extension state (only active in mode == "auto" once matched or freshly built)
        self._ext_pts = []
        self._ext_poses = []
        self._ext_novel_counts = []
        self._ext_cell_sets = []
        self._ext_cell_hits = {}
        self._ext_ready_cells = 0
        self._ext_err_hist = collections.deque(maxlen=40)
        self._ext_scans = 0
        self._ext_novel_pts = 0
        self._last_extend_t = None
        self._ext_occ_ref = None
        self._ext_n3 = None
        self._ext_n5 = None
        self.updating_bg = False
        self._rmax = 11.5

        if self.mode == "manual":
            self.status = "matched"
            self.info = "manual map %s" % (self.active_map or "?")
        elif self.mode == "none":
            self.status = "building"
            self.info = "saved-map search off (self-map only)"
        elif self.candidates:
            self.status = "searching"
            self.info = "waiting for %d probe scans (%d saved map%s)" % (
                self.probe_scans, len(self.candidates), "" if len(self.candidates) == 1 else "s")
        else:
            self.status = "building"
            self.info = "no saved maps in %s; building new map" % (self.map_dir or "(none)")

    def add_probe(self, t, L, ek, frame=None):
        """Buffer well-spaced steady levelled lidar scans for off-GIL candidate matching. Also while a match runs
        (1.5-5 s on the Nano), so the next try can start on fresh scans at once. frame: (arming, EKF frame number), see SelfMap.add()."""
        if self.mode != "auto" or not (self.status == "searching" or self._hint_from_match()):
            return False
        if ek is None or len(L) < self.min_pts or not math.isfinite(float(t)):
            return False
        if not (math.isfinite(float(ek[0])) and math.isfinite(float(ek[1])) and math.isfinite(float(ek[8]))
                and math.isfinite(float(ek[6])) and math.isfinite(float(ek[7]))):
            return False
        # Skip low-altitude takeoff climb scans (furniture/floor clutter, log20 ta=0..2 s)
        if len(ek) >= 10:
            if not (math.isfinite(float(ek[9])) and float(ek[9]) >= self.probe_min_hagl):
                return False
        if len(ek) >= 6:
            if not (math.isfinite(float(ek[5])) and abs(float(ek[5])) <= self.probe_max_vz):
                return False
        tilt = math.degrees(math.hypot(float(ek[6]), float(ek[7])))
        if not (math.isfinite(tilt) and tilt <= 12.0):
            return False
        t_f = float(t)
        if t_f < self._last_probe_t - 0.5:
            # Rebase on backward clock jump so probes never stall for hours
            self._probes, self._views, self._start_ek, self._home_ek = [], [], None, None
            self._last_probe_t = -1e18
            self._last_search_t = -1e18
        if (t_f - self._last_probe_t) < self.probe_dt:
            return False
        mx, my, myaw = float(ek[0]), -float(ek[1]), -float(ek[8])
        if self._view_ref is None or (frame is not None and self._probe_frame is not None and frame[0] != self._probe_frame[0]):
            self._probes, self._views = [], []                  # first scan of a flight
            self._home_ek = self._take_off((mx, my, myaw), frame)
            self._start_ek = (mx, my, myaw) if self.start_known else None
        else:
            gap_frame = self._probe_frame
            # Old scans and views count only in the same EKF frame. The take-off spot (START_REACH_M) stands a small reset, not a jump or a landing.
            if frame != self._probe_frame:
                self._probes, self._views = [], []
            tp, ep = self._view_ref
            dt = t_f - tp
            jump = math.hypot(mx - ep[0], my - ep[1]) > 1.0 + 3.0 * dt or abs(wrap_pi(myaw - ep[2])) > 0.35 + 2.0 * dt
            if dt > 20.0 or jump:
                self._views, self._start_ek = [], None
                if jump or gap_frame is None or frame != gap_frame:  # after a gap in the scans the EKF frame number tells whether the position jumped
                    self._home_ek = None
        self._view_ref, self._probe_frame = (t_f, (mx, my, myaw)), frame
        self._probes.append((t_f, np.asarray(L, dtype=np.float32), (mx, my, myaw)))
        if len(self._probes) > self.probe_scans:
            self._probes.pop(0)
        self._last_probe_t = t_f
        half = self._probes[-(self.probe_scans // 2):]
        if len(half) >= max(2, self.probe_scans // 2) and all(
                math.hypot(half[0][2][0] - v[1][0], half[0][2][1] - v[1][1]) >= MATCH_VIEW_GAP_M for v in self._views):
            self._views.append((_probe_union([p[1] for p in half], [p[2] for p in half]).astype(np.float32), half[0][2]))
            if len(self._views) > MATCH_VIEWS:
                del self._views[1]  # keep the first: take-off is on every map
        return True

    def _take_off(self, ek, frame):
        """-> _home_ek for a flight that begins at EKF pose ek. After a landing at B the drone does not stand at a take-off
        spot of the map: taken for one, a place that looks the same one hall length on wins (test_home_spot.py). The take-off before
        that still holds in the same EKF frame; after a jump of the EKF nothing does."""
        if not self.start_known:
            return None
        old = self._home_ek
        if self._view_ref is None or (old is None and self.status == "searching"):
            return ek                                           # first flight, or nothing to compare with
        if old is None:
            return None
        same = frame is not None and self._probe_frame is not None and frame[1] == self._probe_frame[1]
        at = ek if same else self._view_ref[1]                  # the EKF jumped: where it was before that
        if math.hypot(at[0] - old[0], at[1] - old[1]) <= HOME_SAME_M:
            return ek
        return old if same else None

    def probe_ready(self, t):
        if self.mode != "auto" or self.status != "searching" or self.searching_bg:
            return False
        if not self.candidates or len(self._probes) < self.probe_scans:
            return False
        if self._search_attempts >= self.max_search_attempts:
            return False
        if self._search_attempts > 0:
            if 0.0 <= (t - self._last_search_t) < self.retry_gap_s and self._pending is None:
                return False
        return True

    def hold_self_map(self, t):
        """True while saved maps still get their tries, so a new small map must not be built yet."""
        if self.mode != "auto" or self.status != "searching":
            return False
        if self._first_search_t is None or self._pending is not None:
            return True
        return (self._search_attempts < self.max_search_attempts
                and 0.0 <= t - self._first_search_t < self.search_hold_s)

    def run_match(self, worker=None):
        """Run off-GIL candidate matching on buffered probe scans. Returns (matched, gmap, res_obj)."""
        if not self._probes or not self.candidates:
            self.status = "building"
            return False, None, {"matched": False, "candidates_checked": 0}
        probes = list(self._probes)
        scans = [p[1] for p in probes]
        ekfs = [p[2] for p in probes]
        t_ref = probes[-1][0]
        cands = self._pending[0]["fuller_paths"] if self._pending is not None else self.candidates
        self._search_attempts += 1
        if self._first_search_t is None or t_ref < self._first_search_t:
            self._first_search_t = t_ref
        self._last_search_t = t_ref
        try:
            if worker is not None and worker.alive():
                res_obj, g = worker.match_candidates(
                    cands, scans, ekfs,
                    min_inl=self.min_inl, min_pts=self.min_pts,
                    max_res_m=self.max_res_m, min_agree=self.min_agree, prior_hyps=self._hyps,
                    views=self._views, start_ek=self._start_ek, home_ek=self._home_ek,
                )
            else:
                res_obj = _worker_match_candidates(
                    cands, scans, ekfs,
                    min_inl=self.min_inl, min_pts=self.min_pts,
                    max_res_m=self.max_res_m, min_agree=self.min_agree, prior_hyps=self._hyps,
                    views=self._views, start_ek=self._start_ek, home_ek=self._home_ek,
                )
                g = _payload_to_grid(res_obj) if res_obj.get("matched") else None
        except Exception as e:  # noqa: BLE001
            self.info = "match error: %r" % e
            self._probes = [p for p in self._probes if p[0] > t_ref]
            if self._search_attempts >= self.max_search_attempts:
                if self._pending is not None:
                    return self._adopt(*self._pending)
                self.status = "building"
            return False, None, {"matched": False, "error": repr(e)}

        self.candidates_checked = max(self.candidates_checked, int(res_obj.get("candidates_checked", 0)))
        self._hyps = dict(res_obj.get("hyps") or {})
        if res_obj.get("matched") and g is not None:
            if (res_obj.get("fuller_paths") and self._search_attempts < self.max_search_attempts
                    and t_ref - self._first_search_t < self.fuller_wait_s):
                self._pending = (res_obj, g)
                self.info = "matched %s; trying %d fuller map(s) first" % (
                    os.path.basename(str(res_obj["path"])), len(res_obj["fuller_paths"]))
                self._probes = [p for p in self._probes if p[0] > t_ref]
                self._last_search_t = t_ref
                return False, None, res_obj
            return self._adopt(res_obj, g)
        if self._pending is not None and self._search_attempts >= self.max_search_attempts:
            return self._adopt(*self._pending)

        # Drop the scans just searched & advance _last_search_t by match elapsed time so
        # the next try always uses fresh hover scans instead of failed climb scans (log20).
        self._probes = [p for p in self._probes if p[0] > t_ref]
        self._last_search_t = t_ref + float(res_obj.get("elapsed", 0.0))
        self.away = bool(res_obj.get("away"))
        if self._search_attempts >= self.max_search_attempts:
            self.status = "building"
            self.info = "no match in %d map(s) (%.1f s); building new map" % (
                self.candidates_checked, float(res_obj.get("elapsed", 0.0)))
        else:
            self.info = "no match yet (%d map(s), %.1f s); will retry or build" % (
                self.candidates_checked, float(res_obj.get("elapsed", 0.0)))
        return False, None, res_obj

    def pending_due(self, t):
        """True once the fuller maps had their time (also when too few scans came to retry): adopt the kept match."""
        return (self._pending is not None and not self.searching_bg and self.status == "searching"
                and not 0.0 <= t - self._first_search_t < self.fuller_wait_s)

    def adopt_pending(self):
        return self._adopt(*self._pending)

    def search_again(self):
        """The FC started again, so its EKF has a new frame: search the saved maps as after a start of this program."""
        self._probes, self._views, self._view_ref, self._start_ek, self._home_ek = [], [], None, None, None
        self._last_probe_t = self._last_search_t = -1e18
        self._search_attempts = self.checks = 0
        self._pending = self._first_search_t = self._lock_xy = self._disagree_T = self.map_to_ekf_hint = None
        self._hyps, self._up_hyps, self._fuller = {}, {}, []
        self.lock_pending = self.frozen = False
        self._ok_hist.clear()
        self._clear_ext_buf()
        self._ext_err_hist.clear()
        self._last_extend_t = None
        self.active_map_path, self.active_map, self.match_score = "", None, None
        if self.mode == "auto":  # the map built before the restart is one of them now
            self.candidates = discover_candidate_maps(self.map_dir, max_candidates=self.max_candidates)
        self.status = "searching" if self.mode == "auto" and self.candidates else "building"
        self.info = "FC started again: %d saved map(s) to search" % len(self.candidates)

    def _adopt(self, res_obj, g):
        self._pending = None
        self._clear_ext_buf()  # its points are in the frame of the map before
        self._ext_err_hist.clear()
        self.active_map_path = str(res_obj["path"])
        self.active_map = os.path.basename(self.active_map_path)
        self.match_score = float(res_obj.get("match_score", 0.0))
        self._rmax = float(res_obj.get("rmax", 11.5))
        self.map_to_ekf_hint = (tuple(res_obj["pose0"]), tuple(res_obj["ekf0"]))
        self.by_spot = bool(res_obj.get("by_spot"))
        self.status = "matched"
        self.info = "matched %s (inl %.2f, res %.1f cm, %d/%d scans, %.1f s)" % (
            self.active_map, self.match_score, 100.0 * float(res_obj.get("mean_res_m", 0.0)),
            int(res_obj.get("n_agree", 0)), len(self._probes), float(res_obj.get("elapsed", 0.0)))
        # A map made offline from several flights (hall_map_build.py, scan_loc.py merge) is never written in flight. With
        # a wrong pose the scan looks "new", goes into the map, and then the wrong pose fits perfectly: in the replay of
        # rec_20261219_114213 that held fixes 1.2-2.2 m off at 73-95 % inliers for 80 s. New ground is in the bag anyway.
        self.frozen = int(np.asarray((getattr(g, "extra", None) or {}).get("n_sessions", 1))) >= 2
        self._fuller = [p for p in (res_obj.get("fuller_paths") or []) if p != self.active_map_path]
        self._start_lock(res_obj)
        return True, g, res_obj

    def upgrade_turn(self):
        """True when this check should look at the fuller maps rather than the one in use."""
        return bool(self._fuller) and self.checks % 2 == 1

    def run_upgrade(self, worker=None):
        """Search the fuller saved maps with the probe scans. -> (matched, gmap, res_obj); a match is adopted."""
        probes = list(self._probes)
        t_ref, scans, ekfs = probes[-1][0], [p[1] for p in probes], [p[2] for p in probes]
        self.checks += 1
        g = None
        try:
            if worker is not None and worker.alive():
                res, g = worker.match_candidates(self._fuller, scans, ekfs, min_inl=self.min_inl, prior_hyps=self._up_hyps,
                                                 views=self._views, home_ek=self._home_ek)
            else:
                res = _worker_match_candidates(self._fuller, scans, ekfs, min_inl=self.min_inl, prior_hyps=self._up_hyps,
                                                 views=self._views, home_ek=self._home_ek)
                g = _payload_to_grid(res) if res.get("matched") else None
        except Exception as e:  # noqa: BLE001
            res = {"matched": False, "error": repr(e)}
        self._probes = [p for p in self._probes if p[0] > t_ref]
        self._last_search_t = t_ref
        self._up_hyps = dict(res.get("hyps") or {})
        if not res.get("matched") or g is None:
            return False, None, res
        return self._adopt(res, g)

    # ---- checking a saved-map lock (see __init__) ----
    def _hint_from_match(self):
        return bool(self.status == "matched" and self._lock_xy is not None)

    def _start_lock(self, res_obj):
        self.lock_pending = True
        self._lock_xy = (float(res_obj["ekf0"][0]), float(res_obj["ekf0"][1]))
        self._probes, self._hyps, self._up_hyps, self._disagree_T = [], {}, {}, None
        self._ok_hist.clear()

    def note_status(self, status):
        """Count every scan against the active map (init waits and out-of-height scans are not passed in)."""
        self._ok_hist.append(1 if status in ("init", "ok", "relock", "r2_aid") else 0)

    def check_due(self, t):
        """True when the active map should be searched again with the scans in the probe buffer."""
        if not self._hint_from_match() or self.searching_bg or self.updating_bg or len(self._probes) < self.probe_scans:
            return False
        dt = t - self._last_search_t
        if dt < 0.0:
            self._last_search_t = t
            return False
        if self.lock_pending:
            return dt >= self.check_new_s
        return (dt >= self.check_lost_s and len(self._ok_hist) >= 40
                and sum(self._ok_hist) < 0.30 * len(self._ok_hist))

    def run_check(self, map_pose_of, worker=None):
        """Search the active map again. map_pose_of(ekf FLU pose) -> map pose by the lock in use, or None.
        -> ("same" | "moved" | "none", res_obj). "moved": another place, sure by itself; for a confirmed lock only when a
        second check in a row gives that place too."""
        probes = list(self._probes)
        t_ref, ekfs = probes[-1][0], [p[2] for p in probes]
        self.checks += 1
        cur = map_pose_of(ekfs[-1])
        if cur is None:  # no first fix yet: the hint is the place being checked
            p0, e0 = self.map_to_ekf_hint
            held = _se2_mul(tuple(p0), _se2_inv(tuple(e0)))
        else:
            held = _se2_mul(tuple(cur), _se2_inv(tuple(ekfs[-1])))
        try:
            if worker is not None and worker.alive():
                res, _g = worker.match_candidates([self.active_map_path], [p[1] for p in probes], ekfs,
                                                  prior_hyps=self._hyps, held=held, views=self._views, home_ek=self._home_ek)
            else:
                res = _worker_match_candidates([self.active_map_path], [p[1] for p in probes], ekfs,
                                               prior_hyps=self._hyps, held=held, views=self._views, home_ek=self._home_ek)
        except Exception as e:  # noqa: BLE001
            res = {"matched": False, "error": repr(e)}
        self._probes = [p for p in self._probes if p[0] > t_ref]
        self._last_search_t = t_ref
        self._hyps = dict(res.get("hyps") or {})
        if not res.get("matched"):
            return "none", res
        T = _se2_mul(tuple(res["pose0"]), _se2_inv(tuple(res["ekf0"])))
        cur = _se2_mul(held, ekfs[-1])
        res["pose_now"], res["t_now"] = _se2_mul(T, ekfs[-1]), t_ref
        if (math.hypot(res["pose_now"][0] - cur[0], res["pose_now"][1] - cur[1]) <= MATCH_AGREE_M
                and abs(wrap_pi(res["pose_now"][2] - cur[2])) <= MATCH_AGREE_RAD):
            self._disagree_T = None
            if math.hypot(ekfs[-1][0] - self._lock_xy[0], ekfs[-1][1] - self._lock_xy[1]) >= self.confirm_move_m:
                self.lock_pending = False
            return "same", res
        if self.lock_pending or (self._disagree_T is not None and _same_place(self._disagree_T, T, ekfs[-1])):
            self._disagree_T = None
            return "moved", res
        self._disagree_T = T
        return "none", res

    def prior_from_hint(self, ek):
        """Compute initial map pose prior from matched (pose0, ekf0) + current EKF tuple ek."""
        if self.map_to_ekf_hint is None or ek is None:
            return None
        p0, e0 = self.map_to_ekf_hint
        dyaw = wrap_pi(float(p0[2]) - float(e0[2]))
        c, s = math.cos(dyaw), math.sin(dyaw)
        tx = float(p0[0]) - (c * float(e0[0]) - s * float(e0[1]))
        ty = float(p0[1]) - (s * float(e0[0]) + c * float(e0[1]))
        ex, ey, eyaw = float(ek[0]), -float(ek[1]), -float(ek[8])
        return (c * ex - s * ey + tx, s * ex + c * ey + ty, wrap_pi(eyaw + dyaw))

    def new_save_path(self, fallback_dir=""):
        """Canonical save path for a newly built AutoMap so the next flight finds it in map_dir."""
        d = self.map_dir or fallback_dir
        if not d:
            return None
        return os.path.join(d, "auto_map_%s.npz" % time.strftime("%Y%m%d_%H%M%S", time.gmtime()))

    def on_self_map_built(self, save_path, gmap):
        if save_path:
            self.active_map_path = save_path
            self.active_map = os.path.basename(save_path)
        # SelfMap is built in the live EKF frame (FLU: mx=ex, my=-ey, myaw=-eyaw), so map <-> EKF is identity.
        # Set map_to_ekf_hint so lidar_worker seeds local ICP at the drone's true EKF pose/heading even after
        # self_map_active turns False (fixes cold-start heading lockout at |yaw| > 25 deg or > 2 m from origin).
        self.map_to_ekf_hint = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.status = "ready"
        self.info = "built %s (%d occ)" % (self.active_map or "in-memory", int(gmap.occ.sum()))

    def record_fix(self, t, L, pose_map, prior_ekf, status, rank, inl, speed, tilt_deg, gmap, lxy=None,
                   raw_ekf=None):
        """Gate and buffer a strongly-locked rank-3 frontier scan for safe online map extension.
        Strategy A (slide_stable_r3): when raw_ekf is provided, enforces strict dxy_raw <= 0.30 m,
        da_raw <= 6 deg, AND 0.8-3.0 s temporal slide-stability lookback (rejects growing corridor/
        bystander slides even before 0.30 m; 0 admits on log27 BYST1/BYST2 & INV-3b) while extending
        promptly into unmapped frontiers (inl >= 0.50, lxy0 >= 9.0, n >= 16, >= 5 scans / 40 novel / 3 s ->
        +9.90 m deeper reach, 95.7% excursion lock in log27 closed-loop).
        Returns True when an off-GIL map update should be triggered."""
        if self.mode != "auto" or self.status not in ("matched", "ready") or self.updating_bg or self.lock_pending or self.frozen:
            return False
        if gmap is None or not self.active_map_path:
            return False
        if self.max_occ > 0 and int(gmap.occ.sum()) >= self.max_occ:
            return False
        if (not math.isfinite(float(t)) or not math.isfinite(float(inl))
                or not all(math.isfinite(float(v)) for v in pose_map[:3])):
            return False
        if status not in ("ok", "hover") or rank != 3:
            return False
        t_f = float(t)
        mx, my, myaw = float(pose_map[0]), float(pose_map[1]), float(pose_map[2])
        if prior_ekf is not None:
            if not all(math.isfinite(float(v)) for v in prior_ekf[:3]):
                return False
            dxy_prior = math.hypot(mx - float(prior_ekf[0]), my - float(prior_ekf[1]))
            da_prior = abs(wrap_pi(myaw - float(prior_ekf[2])))
            if dxy_prior > 0.20 or da_prior > math.radians(5.0):
                return False
        l0 = None
        if lxy is not None:
            l0 = float(lxy[0])
            if not math.isfinite(l0):
                return False

        # Raw-EKF temporal slide-stability check (Strategy A): record rank-3 ok/hover (pose_map - raw_ekf)
        # over 0.8-3.0 s to reject growing bystander/corridor slides AND strictly cap dxy_raw <= 0.30 m.
        if raw_ekf is not None:
            if not all(math.isfinite(float(v)) for v in raw_ekf[:3]):
                return False
            ex_e = mx - float(raw_ekf[0])
            ey_e = my - float(raw_ekf[1])
            dxy_raw = math.hypot(ex_e, ey_e)
            da_raw = abs(wrap_pi(myaw - float(raw_ekf[2])))
            if self._ext_err_hist and t_f < self._ext_err_hist[-1][0] - 0.5:
                self._ext_err_hist.clear()
            self._ext_err_hist.append((t_f, ex_e, ey_e))
            while self._ext_err_hist and (t_f - self._ext_err_hist[0][0]) > 3.5:
                self._ext_err_hist.popleft()
            slide_growing = False
            for h in self._ext_err_hist:
                dt_h = t_f - h[0]
                if 0.8 <= dt_h <= 3.0:
                    e_o = math.hypot(h[1], h[2])
                    if (dxy_raw - e_o) > 0.12 and math.hypot(ex_e - h[1], ey_e - h[2]) > 0.18:
                        slide_growing = True
                    break
            if dxy_raw > 0.30 or da_raw > math.radians(6.0) or slide_growing:
                return False
            # Raw-EKF stability verified: Strategy A frontier thresholds admit sparse corridor/excursion scans
            req_inl = min(self.extend_min_inl, 0.50)
            req_lxy0 = min(self.extend_min_lxy0, 9.0)
            req_pts = min(self.min_pts, 16)
        else:
            # Legacy callers without raw_ekf verification keep stricter unverified frontier thresholds
            req_inl = self.extend_min_inl
            req_lxy0 = self.extend_min_lxy0
            req_pts = self.min_pts

        if inl < req_inl or len(L) < req_pts:
            return False
        if l0 is not None and l0 < req_lxy0:
            return False
        if not (math.isfinite(speed) and speed <= 0.8 and math.isfinite(tilt_deg) and tilt_deg <= 10.0):
            return False
        c, s = math.cos(myaw), math.sin(myaw)
        L_arr = np.asarray(L, dtype=np.float32)
        fin_l = np.isfinite(L_arr[:, 0]) & np.isfinite(L_arr[:, 1])
        L_arr = L_arr[fin_l]
        if len(L_arr) < req_pts:
            return False
        W = np.empty((len(L_arr), 2), dtype=np.float32)
        W[:, 0] = c * L_arr[:, 0] - s * L_arr[:, 1] + mx
        W[:, 1] = s * L_arr[:, 0] + c * L_arr[:, 1] + my
        ok, d, _, _, _ = gmap.lookup(W.astype(np.float64))
        novel_mask = (~ok) | (d > 0.15)
        novel = int(np.sum(novel_mask))
        if novel <= 0:
            return False
        # AM-03: buffer ONLY genuinely novel points (outside grid or d > 0.15 m) PLUS sparse-frontier
        # gap-fill points (unoccupied cells at 0.04 < d <= 0.15 m where existing occupancy is sparse,
        # filling dotted far walls to 1-cell completeness without thickening already-solid walls).
        keep_mask = novel_mask.copy()
        cand_gap = ok & (d > 0.04) & (d <= 0.15)
        if np.any(cand_gap) and gmap.nx > 0 and gmap.ny > 0:
            if self._ext_occ_ref is not gmap.occ:
                occ_i = gmap.occ.astype(np.int32)
                gh, gw = occ_i.shape
                sat = np.zeros((gh + 5, gw + 5), dtype=np.int32)
                sat[3:gh + 3, 3:gw + 3] = occ_i
                sat = sat.cumsum(axis=0).cumsum(axis=1)
                self._ext_n3 = (sat[4:gh + 4, 4:gw + 4] - sat[1:gh + 1, 4:gw + 4]
                                - sat[4:gh + 4, 1:gw + 1] + sat[1:gh + 1, 1:gw + 1])
                self._ext_n5 = (sat[5:gh + 5, 5:gw + 5] - sat[0:gh, 5:gw + 5]
                                - sat[5:gh + 5, 0:gw] + sat[0:gh, 0:gw])
                self._ext_occ_ref = gmap.occ
            ix_c = np.clip(np.floor((W[cand_gap, 0] - gmap.origin[0]) / gmap.res).astype(np.int32), 0, gmap.nx - 1)
            iy_c = np.clip(np.floor((W[cand_gap, 1] - gmap.origin[1]) / gmap.res).astype(np.int32), 0, gmap.ny - 1)
            c3 = self._ext_n3[iy_c, ix_c]
            c5 = self._ext_n5[iy_c, ix_c]
            dc = d[cand_gap]
            # 1-cell gap/tip (<= 0.08 m): allow only if 3x3 <= 2 and 5x5 <= 4 (blocks solid-wall jitter).
            # 2-cell gap (0.08..0.15 m): allow only next to an isolated far dot (5x5 <= 1).
            sparse_gap = ((dc <= 0.08) & (c3 <= 2) & (c5 <= 4)) | ((dc > 0.08) & (c5 <= 1))
            keep_mask[np.flatnonzero(cand_gap)[sparse_gap]] = True
        if self._last_extend_t is not None and t_f < self._last_extend_t - 0.5:
            self._clear_ext_buf()
            self._ext_err_hist.clear()
            self._last_extend_t = t_f
        W_keep = W[keep_mask]
        W_nov = W[novel_mask]
        res_g = float(gmap.res) if gmap.res > 0 else 0.05
        ox_g, oy_g = float(gmap.origin[0]), float(gmap.origin[1])
        ix_k = np.floor((W_nov[:, 0] - ox_g) / res_g).astype(np.int32)
        iy_k = np.floor((W_nov[:, 1] - oy_g) / res_g).astype(np.int32)
        scan_cells = set(zip(ix_k.tolist(), iy_k.tolist()))
        self._ext_pts.append(W_keep)
        self._ext_poses.append((t_f, mx, my, myaw))
        self._ext_novel_counts.append(novel)
        self._ext_cell_sets.append(scan_cells)
        self._ext_novel_pts += novel
        min_h = self.extend_min_hits
        for cell in scan_cells:
            c_new = self._ext_cell_hits.get(cell, 0) + 1
            self._ext_cell_hits[cell] = c_new
            if c_new == min_h:
                self._ext_ready_cells += 1
        # Bound RAM & pipe payload on 4 GB Jetson Nano: evict stale novel scans and cap total buffered scans
        max_age_s = max(2.0 * self.extend_period_s, 30.0)
        while self._ext_poses and (t_f - self._ext_poses[0][0]) > max_age_s:
            self._evict_oldest_ext()
        while len(self._ext_pts) > self.max_ext_scans:
            self._evict_oldest_ext()
        self._ext_scans = len(self._ext_pts)
        if self._last_extend_t is None:
            self._last_extend_t = t_f
        due_time = (t_f - self._last_extend_t) >= self.extend_period_s
        enough_novel = (
            self._ext_novel_pts >= self.extend_min_novel_pts
            and self._ext_ready_cells >= self.extend_min_new_cells
        )
        # Fast frontier trigger when flying into newly unmapped space (e.g. log27 -8 m excursion):
        # require >= max(extend_min_new_cells, 10) repeatable novel cells (50 cm of real wall with >= min_hits
        # hits) instead of raw transient noise rays, stopping 1-cell rebuild spam (log31: 24 rebuilds, 26.1 s CPU).
        fast_frontier = (
            self._ext_novel_pts >= max(self.extend_min_novel_pts, 40)
            and self._ext_ready_cells >= max(self.extend_min_new_cells, 10)
            and self._ext_scans >= min(self.extend_min_scans, 5)
            and (t_f - self._last_extend_t) >= min(self.extend_period_s, 3.0)
        )
        return bool((due_time and self._ext_scans >= self.extend_min_scans and enough_novel) or fast_frontier)

    def record_frontier_scan(self, t, L, pose_map, speed, tilt_deg, yaw_rate_rads, gmap,
                             vio_q=0, vio_n_feat=0, vio_phys_err=None, ekf_suspect=False,
                             dt_since_r3=999.0, dist_since_r3=999.0):
        """Safe VIO-anchored online frontier extension when flying past a takeoff-only map boundary.

        Solves Flight #11's AutoMap deadlock (record_fix required rank==3, rejecting 100% of 2-12 m
        corridor/out-of-map scans so only +10 cells were added). Strict anti-smear invariants:
          - Healthy F=ma-verified VIO (q >= 80, n_feat >= 8, vio_phys_err <= 0.22 m/s, not ekf_suspect)
          - Tight drift budget since last rank-3 global lock (<= 12 s and <= 6.0 m traveled)
          - Low dynamics (speed <= 0.90 m/s, tilt <= 10 deg, |wz| <= 15 deg/s)
          - Existing-wall consistency check: if >= 6 beams overlap gmap (< 0.50 m), median residual <= 0.06 m
          - Novel-only buffering requiring >= extend_min_hits (3) distinct scans per 5 cm cell.
        Returns True when an off-GIL map update should be triggered."""
        if self.mode != "auto" or self.status not in ("matched", "ready") or self.updating_bg or self.lock_pending or self.frozen:
            return False
        if gmap is None or not self.active_map_path or bool(ekf_suspect):
            return False
        if self.max_occ > 0 and int(gmap.occ.sum()) >= self.max_occ:
            return False
        try:
            t_f = float(t)
            mx, my, myaw = float(pose_map[0]), float(pose_map[1]), float(pose_map[2])
            spd = float(speed)
            tld = float(tilt_deg)
            wzr = float(yaw_rate_rads)
            dt_r3 = float(dt_since_r3)
            dist_r3 = float(dist_since_r3)
            vq = int(vio_q)
            vnf = int(vio_n_feat)
        except (TypeError, ValueError, IndexError):
            return False
        if not (math.isfinite(t_f) and math.isfinite(mx) and math.isfinite(my) and math.isfinite(myaw)
                and math.isfinite(spd) and math.isfinite(tld) and math.isfinite(wzr)
                and math.isfinite(dt_r3) and math.isfinite(dist_r3)):
            return False
        if vq < 80 or vnf < 8:
            return False
        if vio_phys_err is not None:
            try:
                vpe = float(vio_phys_err)
                if not math.isfinite(vpe) or vpe > 0.22:
                    return False
            except (TypeError, ValueError):
                return False
        if not (0.0 <= dt_r3 <= 12.0 and 0.0 <= dist_r3 <= 6.0):
            return False
        if spd > 0.90 or tld > 10.0 or abs(wzr) > math.radians(15.0):
            return False
        L_arr = np.asarray(L, dtype=np.float32)
        if L_arr.ndim != 2 or L_arr.shape[1] < 2 or len(L_arr) < 10:
            return False
        fin_l = np.isfinite(L_arr[:, 0]) & np.isfinite(L_arr[:, 1])
        L_arr = L_arr[fin_l, :2]
        if len(L_arr) < 10:
            return False
        c, s = math.cos(myaw), math.sin(myaw)
        W = np.empty((len(L_arr), 2), dtype=np.float32)
        W[:, 0] = c * L_arr[:, 0] - s * L_arr[:, 1] + mx
        W[:, 1] = s * L_arr[:, 0] + c * L_arr[:, 1] + my
        ok, d, _, _, _ = gmap.lookup(W.astype(np.float64))
        # Anti-smear consistency gate: any beams that DO overlap existing mapped walls must match within <= 6 cm
        overlap = ok & np.isfinite(d) & (d < 0.50)
        if int(np.sum(overlap)) >= 6 and float(np.median(d[overlap])) > 0.06:
            return False
        novel_mask = (~ok) | (d > 0.15)
        novel = int(np.sum(novel_mask))
        if novel < 4:
            return False
        if self._last_extend_t is not None and t_f < self._last_extend_t - 0.5:
            self._clear_ext_buf()
            self._ext_err_hist.clear()
            self._last_extend_t = t_f
        W_nov = W[novel_mask]
        res_g = float(gmap.res) if gmap.res > 0 else 0.05
        ox_g, oy_g = float(gmap.origin[0]), float(gmap.origin[1])
        ix_k = np.floor((W_nov[:, 0] - ox_g) / res_g).astype(np.int32)
        iy_k = np.floor((W_nov[:, 1] - oy_g) / res_g).astype(np.int32)
        scan_cells = set(zip(ix_k.tolist(), iy_k.tolist()))
        self._ext_pts.append(W_nov)
        self._ext_poses.append((t_f, mx, my, myaw))
        self._ext_novel_counts.append(novel)
        self._ext_cell_sets.append(scan_cells)
        self._ext_novel_pts += novel
        min_h = self.extend_min_hits
        for cell in scan_cells:
            c_new = self._ext_cell_hits.get(cell, 0) + 1
            self._ext_cell_hits[cell] = c_new
            if c_new == min_h:
                self._ext_ready_cells += 1
        max_age_s = max(2.0 * self.extend_period_s, 30.0)
        while self._ext_poses and (t_f - self._ext_poses[0][0]) > max_age_s:
            self._evict_oldest_ext()
        while len(self._ext_pts) > self.max_ext_scans:
            self._evict_oldest_ext()
        self._ext_scans = len(self._ext_pts)
        if self._last_extend_t is None:
            self._last_extend_t = t_f
        due_time = (t_f - self._last_extend_t) >= self.extend_period_s
        enough_novel = (
            self._ext_novel_pts >= self.extend_min_novel_pts
            and self._ext_ready_cells >= self.extend_min_new_cells
        )
        fast_frontier = (
            self._ext_novel_pts >= max(self.extend_min_novel_pts, 40)
            and self._ext_ready_cells >= max(self.extend_min_new_cells, 10)
            and self._ext_scans >= min(self.extend_min_scans, 5)
            and (t_f - self._last_extend_t) >= min(self.extend_period_s, 3.0)
        )
        return bool((due_time and self._ext_scans >= self.extend_min_scans and enough_novel) or fast_frontier)

    def _clear_ext_buf(self):
        self._ext_pts, self._ext_poses, self._ext_novel_counts = [], [], []
        self._ext_cell_sets = []
        self._ext_cell_hits = {}
        self._ext_ready_cells = 0
        self._ext_scans, self._ext_novel_pts = 0, 0

    def _evict_oldest_ext(self):
        self._ext_pts.pop(0)
        self._ext_poses.pop(0)
        self._ext_novel_pts -= self._ext_novel_counts.pop(0)
        old_cells = self._ext_cell_sets.pop(0) if self._ext_cell_sets else ()
        min_h = self.extend_min_hits
        for cell in old_cells:
            c_prev = self._ext_cell_hits.get(cell, 0)
            if c_prev == min_h:
                self._ext_ready_cells = max(0, self._ext_ready_cells - 1)
            if c_prev <= 1:
                self._ext_cell_hits.pop(cell, None)
            else:
                self._ext_cell_hits[cell] = c_prev - 1

    def run_extend(self, t, gmap, worker=None):
        """Merge buffered novel scans into gmap off-GIL, run sanity checks, and save atomically."""
        if not self._ext_pts or gmap is None:
            return False, None, "nothing_to_extend"
        orig_occ = int(gmap.occ.sum())
        if self.max_occ > 0 and orig_occ >= self.max_occ:
            self._clear_ext_buf()
            self._last_extend_t = float(t)
            self.info = "update skipped (max_occ_reached_%d)" % orig_occ
            return False, None, "max_occ_reached"
        valid_ext = [w for w in self._ext_pts if len(w) > 0]
        if not valid_ext:
            self._clear_ext_buf()
            self._last_extend_t = float(t)
            return False, None, "nothing_to_extend"
        prev_status = self.status
        self.status = "updating"
        old_pts = _extract_grid_occ_points(gmap)
        new_pts = np.concatenate(valid_ext, axis=0)
        old_poses = (getattr(gmap, "extra", None) or {}).get("poses")
        new_poses = np.asarray(self._ext_poses, dtype=np.float64)
        if old_poses is not None and len(old_poses) > 0:
            op = np.asarray(old_poses, dtype=np.float64)
            if op.ndim == 2 and op.shape[1] == 4:
                all_poses = np.concatenate([op, new_poses], axis=0)
            else:
                all_poses = new_poses
        else:
            all_poses = new_poses
        # AM-04: cap saved pose history to exact 2000 evenly-spaced rows (preserves poses[0] anchor & latest pose)
        if len(all_poses) > 2000:
            all_poses = all_poses[np.linspace(0, len(all_poses) - 1, 2000, dtype=int)]
        try:
            if worker is not None and worker.alive():
                res_obj, g_new = worker.extend_grid(
                    old_pts, new_pts, all_poses, res=gmap.res, min_hits=self.extend_min_hits,
                    save_path=self.active_map_path, orig_occ_count=orig_occ, rmax=self._rmax,
                    old_origin=gmap.origin, max_occ=self.max_occ,
                )
            else:
                res_obj = _worker_extend_grid(
                    old_pts, new_pts, all_poses, res=gmap.res, min_hits=self.extend_min_hits,
                    save_path=self.active_map_path, orig_occ_count=orig_occ, rmax=self._rmax,
                    old_origin=gmap.origin, max_occ=self.max_occ,
                )
                g_new = _payload_to_grid(res_obj, poses_f64=all_poses) if res_obj.get("ok") else None
        except Exception as e:  # noqa: BLE001
            self.status = prev_status
            self.info = "update error: %r" % e
            self._clear_ext_buf()
            self._last_extend_t = float(t)
            return False, None, repr(e)

        self._clear_ext_buf()
        self._ext_occ_ref = self._ext_n3 = self._ext_n5 = None
        self._last_extend_t = float(t)
        self.status = prev_status
        if res_obj.get("ok") and g_new is not None:
            self.updates += 1
            self.info = "updated %s #%d (%d -> %d occ, %.1f s)" % (
                self.active_map or "?", self.updates, orig_occ, int(g_new.occ.sum()),
                float(res_obj.get("elapsed", 0.0)))
            return True, g_new, self.info
        reason = str(res_obj.get("reason") or "rejected")
        self.info = "update skipped (%s)" % reason
        return False, None, reason

    def status_dict(self):
        return {
            "mode": self.mode,
            "status": self.status,
            "active_map": self.active_map,
            "candidates_checked": int(self.candidates_checked),
            "match_score": round(self.match_score, 3) if self.match_score is not None else None,
            "updates": int(self.updates),
            "lock": "none" if self.status not in ("matched", "updating") else ("checking" if self.lock_pending else "sure"),
            "info": self.info,
            "away": bool(self.away and self.status in ("searching", "building")),
        }


def map_place(auto_map, m2e, ek):
    """For missions with points in the lidar map: where the map lies in the EKF's frame, and where the drone is in the map (x, y, heading
    in deg, to note down a waypoint). "sure": a later check agreed, or the lock had to fit the take-off spots named in the map."""
    if m2e is None or auto_map.status not in ("matched", "updating") or not auto_map.active_map:
        return None
    o = {"map": auto_map.active_map, "tf": [round(float(v), 4) for v in m2e], "sure": bool(not auto_map.lock_pending or auto_map.by_spot)}
    if ek is not None:
        rx, ry = rot2_xy(-m2e[2], ek[0] - m2e[0], ek[1] - m2e[1])
        o["xy"] = [round(rx, 2), round(-ry, 2)]
        o["yaw_deg"] = round(math.degrees(wrap_pi(ek[8] - m2e[2])), 1)
    return o


class AsyncLogWriter(object):
    """Non-blocking background CSV writer so SD card writeback stalls never block EV publishing."""

    def __init__(self, path, header):
        self._f = open(path, "w")
        self._f.write(header)
        self._f.flush()
        self._q = collections.deque(maxlen=4000)
        self._ev = threading.Event()
        self._closed = False
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def write(self, line):
        if not self._closed:
            self._q.append(line)
            self._ev.set()

    def _run(self):
        while not self._closed or self._q:
            if not self._q:
                self._ev.wait(0.5)
                self._ev.clear()
            batch = []
            while self._q and len(batch) < 256:
                try:
                    batch.append(self._q.popleft())
                except IndexError:
                    break
            if batch:
                try:
                    self._f.write("".join(batch))
                    self._f.flush()
                except (OSError, ValueError):
                    break

    def close(self):
        self._closed = True
        self._ev.set()
        self._thr.join(timeout=5.0)
        try:
            self._f.close()
        except OSError:
            pass


class _PrefixTiltTracker(object):
    """O(log N) bisect + O(1) prefix-sum integrator for tilt-predicted NED velocity change.
    Exact match to linear-interpolated trapezoidal integration over ekf_buf (~9x faster on Nano)."""

    def __init__(self, maxlen=400):
        self.maxlen = int(maxlen)
        self.ts = []
        # Each tuple: (t, vx, vy, ax_w, ay_w, bad, I_ax, I_ay, bad_cum, h)
        self.buf = []

    def clear(self):
        self.ts.clear()
        self.buf.clear()

    def append(self, t, vx, vy, r, p, y, h):
        valid = (math.isfinite(r) and math.isfinite(p) and math.isfinite(y) and math.isfinite(h)
                 and h >= 0.25 and abs(r) <= 0.70 and abs(p) <= 0.70)
        if valid:
            ax_b = -9.81 * math.tan(p)
            ay_b = 9.81 * math.tan(r) / max(math.cos(p), 0.5)
            cy, sy = math.cos(y), math.sin(y)
            ax_w = cy * ax_b - sy * ay_b
            ay_w = sy * ax_b + cy * ay_b
            bad = 0
        else:
            ax_w = ay_w = 0.0
            bad = 1
        if not self.buf:
            self.ts.append(t)
            self.buf.append((t, vx, vy, ax_w, ay_w, bad, 0.0, 0.0, bad, h))
        else:
            prev = self.buf[-1]
            dt = t - prev[0]
            if dt < 0.0:
                dt = 0.0
            self.ts.append(t)
            self.buf.append((
                t, vx, vy, ax_w, ay_w, bad,
                prev[6] + 0.5 * (prev[3] + ax_w) * dt,
                prev[7] + 0.5 * (prev[4] + ay_w) * dt,
                prev[8] + bad, h,
            ))
            if len(self.buf) > self.maxlen:
                self.ts.pop(0)
                self.buf.pop(0)

    def ekf_tilt_dv(self, t0, t1, wx, wy, min_span=0.28, use_bias=True):
        ts, buf = self.ts, self.buf
        if len(ts) < 2 or not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0:
            return None
        pad = min(0.08, max(0.02, 0.25 * (t1 - t0)))
        i0 = bisect.bisect_left(ts, t0 - pad)
        i1 = bisect.bisect_right(ts, t1 + pad) - 1
        if i1 - i0 + 1 < (3 if min_span >= 0.20 else 2):
            return None
        bad_before = buf[i0 - 1][8] if i0 > 0 else 0
        if (buf[i1][8] - bad_before) > 0 or buf[i0][9] < 0.30 or buf[i1][9] < 0.30:
            return None
        t_start = t0 if t0 > ts[i0] else ts[i0]
        t_end = t1 if t1 < ts[i1] else ts[i1]
        span = t_end - t_start
        if span < min_span:
            return None

        def _eval_at(t_q):
            j = bisect.bisect_right(ts, t_q, i0, i1 + 1) - 1
            if j < i0:
                j = i0
            if j >= i1 or ts[j] >= t_q:
                b = buf[j]
                return b[6], b[7], b[1], b[2]
            b0, b1 = buf[j], buf[j + 1]
            dt = b1[0] - b0[0]
            if dt <= 0.0:
                return b0[6], b0[7], b0[1], b0[2]
            ds = t_q - b0[0]
            f = ds / dt
            ax_q = b0[3] + f * (b1[3] - b0[3])
            ay_q = b0[4] + f * (b1[4] - b0[4])
            return (b0[6] + 0.5 * (b0[3] + ax_q) * ds,
                    b0[7] + 0.5 * (b0[4] + ay_q) * ds,
                    b0[1] + f * (b1[1] - b0[1]),
                    b0[2] + f * (b1[2] - b0[2]))

        iax0, iay0, vx0, vy0 = _eval_at(t_start)
        iax1, iay1, vx1, vy1 = _eval_at(t_end)
        dvx = iax1 - iax0
        dvy = iay1 - iay0
        if use_bias and (wx != 0.0 or wy != 0.0):
            dvx -= wx * span
            dvy -= wy * span
        return (dvx, dvy, vx1 - vx0, vy1 - vy0, 0.5 * (vx0 + vx1), 0.5 * (vy0 + vy1), span)


class SupervisorTiming(object):
    """Best-effort trace of the first self-map build and the EV timer; never used by the estimator.

    One row per completed tick, plus map worker landmarks. Sort by mono_s (the threads can interleave).
    ros_s is the supervisor time used for that tick, or the triggering scan stamp on map_request.
    tick_dt_ms is start-to-start. pub_dt_ms is between local publish() returns (including velocity_only
    and empty_ev), NOT FC receipt. pub_build_overlap_ms is the intersection of that interval with the first
    build, not a claim that the build caused a delay. Empty cells mean unavailable, not zero.
    """

    HEADER = "event,mono_s,ros_s,tick_mono_s,tick_dt_ms,pub_dt_ms,pub_build_overlap_ms\n"

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.writer = None
        self.tick = self.prev_tick = self.prev_pub = None
        self.build = (None, None)

    def open(self, path):
        try:
            self.writer = AsyncLogWriter(path, self.HEADER)
        except Exception:  # diagnostics must not prevent EV startup
            pass

    def mark(self, event, ros=None):
        if self.writer is None:
            return
        try:
            now = self.clock()
            if event == "tick":
                self.prev_tick, self.tick = self.tick, now
                return  # enqueue once, after publishing or deciding to skip
            tick = tick_dt = pub_dt = overlap = ""
            if event.startswith("map_"):
                # Only the first-build worker replaces this immutable pair. No supervisor lock or
                # waiting for that worker in the timer, even if both build edges fall between ticks.
                if event == "map_start":
                    self.build = (now, None)
                elif event in ("map_built", "map_failed"):
                    self.build = (self.build[0], now)
            else:
                tick = "%.6f" % self.tick
                if self.prev_tick is not None:
                    tick_dt = "%.3f" % ((self.tick - self.prev_tick) * 1000)
                if event in ("published", "velocity_only", "empty_ev"):
                    if self.prev_pub is not None:
                        pub_dt = "%.3f" % ((now - self.prev_pub) * 1000)
                        start, end = self.build
                        stop = now if end is None else min(now, end)
                        dt = 0.0 if start is None else max(0.0, stop - max(start, self.prev_pub))
                        overlap = "%.3f" % (dt * 1000)
                    self.prev_pub = now
            self.writer.write("%s,%.6f,%s,%s,%s,%s,%s\n" % (
                event, now, "" if ros is None else "%.9f" % ros, tick, tick_dt, pub_dt, overlap))
        except Exception:  # never propagate a clock, formatting or trace writer failure to the publisher
            pass

    def close(self):
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:
                pass


class PositionSupervisor(object):
    """Pure-Python/numpy slow absolute position supervisor (no ROS dependency).

    Feed EKF state (on_ekf_att, on_ekf_lpos, on_rc), VIO (on_features, on_vio_pose), and lidar
    scan-to-map fixes (on_lidar_fix), then call step(now) at rate_hz to get either None
    (publish nothing) or a VehicleOdometry payload dict.
    """

    LOG_HEADER = (
        "t,stamp,source,hover,ekf_x,ekf_y,ekf_yaw,ref_x,ref_y,ref_yaw,"
        "pub_x,pub_y,pub_yaw,pos_std,yaw_std,corr_m,innov_m,lidar_rank,lidar_inl,vio_q,vio_why,reanchors\n"
    )
    LIDAR_LOG_HEADER = (
        "t_scan,status,rank,n_raw,n_matched,inl,lxy0,lxy1,lam2,thr,mx,my,myaw,"
        "prior_ekf_x,prior_ekf_y,prior_ekf_yaw,prior_icp_x,prior_icp_y,prior_icp_yaw,"
        "map_tx,map_ty,map_dyaw,u_px,u_py,icp_ms,did_search\n"
    )

    def __init__(
        self,
        rate_hz=10.0,
        v_nudge=0.08,
        yaw_nudge_deg=8.0,
        max_lead=0.25,
        max_yaw_lead_deg=12.0,
        pos_std_hover=0.20,
        pos_std_lidar=0.22,
        pos_std_lidar_yaw=0.90,
        pos_std_vio=0.35,
        pos_std_r2_vio=0.45,
        pos_std_r2_unconstrained=10.0,
        yaw_std_hover=0.10,
        yaw_std_lidar=0.10,
        yaw_std_vio=0.25,
        hover_speed=0.10,
        hover_tilt_deg=10.0,
        hover_min_pts=28,
        hover_min_inl=0.60,
        hover_settle_s=0.5,
        stick_dz=0.08,
        lidar_min_pts=24,
        lidar_min_inl=0.50,
        lidar_max_step=0.35,
        lidar_max_dyaw_deg=3.0,
        lidar_max_dyaw_rate_deg=4.0,
        lidar_rej_lost=5,
        lidar_relock_gap_s=2.0,
        lidar_relock_max_yaw_deg=20.0,
        stale_s=0.5,
        lidar_stale_s=1.2,
        lidar_drop_grace_s=0.35,
        holdover_s=2.5,
        holdover_vel_s=9.0,
        pos_std_holdover=1.50,
        yaw_std_holdover=0.50,
        vio_feat_min=2,
        vio_feat_good=8,
        vio_sigma_rate=0.05,
        vio_settle_s=0.8,
        vio_speed_max=2.5,
        vio_acc_max=30.0,
        vio_gap_s=1.2,
        vio_jump_m=0.25,
        vio_ekf_err_m=0.35,
        vio_yaw_jump_deg=8.0,
        vio_ekf_yaw_err_deg=8.0,
        vio_q_recover=65,
        vio_q_hold=0.5,
        allow_vio=True,
        allow_lidar=True,
        log=None,
        v_nudge_max=None,
        v_nudge_gain=0.60,
        v_corr_hover=0.010,
        lidar_relock_min_pts=None,
        lidar_relock_min_inl=None,
        lidar_relock_max_dxy=0.15,
        lidar_relock_max_da_deg=2.5,
        lidar_relock_min_cond=1.5,
        lidar_relock_keep_m=0.0,
        vio_gyro_yaw_err_deg=3.0,
        vio_vel_fallback=True,
        vio_vel_std=0.25,
        vio_vel_max_lead=0.55,
        ekf_phys_err_thr=0.38,
        ekf_suspect_hold_s=6.0,
        drag_cd=0.15,
        odom_bridge_max_s=45.0,
        odom_bridge_max_dist=18.0,
        odom_bridge_max_std=1.10,
        odom_bridge_min_inl=0.45,
        odom_bridge_vel_gate=0.35,
        lidar_window_scans=5,
        use_fusion_ekf=False,
        visual_stale_s=2.0,
    ):
        self.rate_hz = float(rate_hz)
        self.v_nudge = float(v_nudge)
        if v_nudge_max is None:
            self.v_nudge_max = 0.36 if self.v_nudge >= 0.07 else self.v_nudge
        else:
            self.v_nudge_max = max(self.v_nudge, float(v_nudge_max))
        self.v_nudge_gain = float(v_nudge_gain)
        self.v_corr_hover = max(0.0, float(v_corr_hover))
        self.yaw_nudge = math.radians(yaw_nudge_deg)
        self.max_lead = float(max_lead)
        self.max_yaw_lead = math.radians(max_yaw_lead_deg)

        self.pos_std_hover = float(pos_std_hover)
        self.pos_std_lidar = float(pos_std_lidar)
        self.pos_std_lidar_yaw = float(pos_std_lidar_yaw)
        self.pos_std_vio = float(pos_std_vio)
        self.pos_std_r2_vio = float(pos_std_r2_vio)
        self.pos_std_r2_unconstrained = float(pos_std_r2_unconstrained)
        self.yaw_std_hover = float(yaw_std_hover)
        self.yaw_std_lidar = float(yaw_std_lidar)
        self.yaw_std_vio = float(yaw_std_vio)

        self.hover_speed = float(hover_speed)
        self.hover_tilt_deg = float(hover_tilt_deg)
        self.hover_min_pts = int(hover_min_pts)
        self.hover_min_inl = float(hover_min_inl)
        self.hover_settle_s = float(hover_settle_s)
        self.stick_dz = float(stick_dz)

        self.lidar_min_pts = int(lidar_min_pts)
        self.lidar_min_inl = float(lidar_min_inl)
        self.lidar_max_step = float(lidar_max_step)
        self.lidar_max_dyaw_deg = float(lidar_max_dyaw_deg)
        self.lidar_max_dyaw_rate_deg = float(lidar_max_dyaw_rate_deg)
        self.lidar_rej_lost = int(lidar_rej_lost)
        self.lidar_relock_gap_s = float(lidar_relock_gap_s)
        self.lidar_relock_max_yaw_deg = float(lidar_relock_max_yaw_deg)
        self.lidar_relock_min_pts = int(lidar_relock_min_pts) if lidar_relock_min_pts is not None else (
            max(self.lidar_min_pts, 26)
        )
        self.lidar_relock_min_inl = float(lidar_relock_min_inl) if lidar_relock_min_inl is not None else (
            0.65 if self.lidar_min_inl >= 0.50 else self.lidar_min_inl
        )
        self.lidar_relock_max_dxy = float(lidar_relock_max_dxy)
        self.lidar_relock_max_da = math.radians(lidar_relock_max_da_deg)
        self.lidar_relock_min_cond = float(lidar_relock_min_cond)
        self.lidar_relock_keep_m = float(lidar_relock_keep_m)
        self.map_moves = 0      # relocks that moved the map instead of the drone
        self._reck = collections.deque(maxlen=2000)      # (t, EKF minus belly dead reckoning north, east): see _relock_is_other_bay
        self.lidar_search_next = False
        self.stale_s = float(stale_s)
        # Lidar fixes may be older than VIO before they count as stale (2026-12-12, log146): a fix arrives 0.24-0.44 s
        # after its scan time (one 167 ms turn + 86-270 ms ICP), so with the 0.5 s limit 73 % of the 10 Hz ticks
        # between fixes fell back to VIO and back again: 235 source switches in 150 s, each a re-anchor. Between
        # fixes the lidar position is carried forward with the EKF's own motion (cm-accurate over 1 s).
        self.lidar_stale_s = max(float(lidar_stale_s), self.stale_s)
        self.lidar_drop_grace_s = max(0.0, float(lidar_drop_grace_s))
        self.holdover_s = float(holdover_s)
        self.holdover_vel_s = max(self.holdover_s, float(holdover_vel_s))
        self.pos_std_holdover = float(pos_std_holdover)
        self.yaw_std_holdover = float(yaw_std_holdover)

        self.vio_feat_min = int(vio_feat_min)
        self.vio_feat_good = int(vio_feat_good)
        self.vio_sigma_rate = float(vio_sigma_rate)
        self.vio_settle_s = float(vio_settle_s)
        self.vio_speed_max = float(vio_speed_max)
        self.vio_acc_max = float(vio_acc_max)
        self.vio_gap_s = float(vio_gap_s)
        self.vio_jump_m = float(vio_jump_m)
        self.vio_ekf_err_m = float(vio_ekf_err_m)
        self.vio_yaw_jump_deg = float(vio_yaw_jump_deg)
        self.vio_ekf_yaw_err_deg = float(vio_ekf_yaw_err_deg)
        self.vio_gyro_yaw_err_deg = float(vio_gyro_yaw_err_deg)
        self.vio_q_recover = int(vio_q_recover)
        self.vio_q_hold = float(vio_q_hold)
        self.vio_vel_fallback = bool(vio_vel_fallback)
        self.vio_vel_std = float(vio_vel_std)
        self.vio_vel_max_lead = float(vio_vel_max_lead)
        self.ekf_phys_err_thr = float(ekf_phys_err_thr)
        self.ekf_suspect_hold_s = float(ekf_suspect_hold_s)
        self.drag_cd = max(0.0, float(drag_cd))
        self.odom_bridge_max_s = max(0.0, float(odom_bridge_max_s))
        self.odom_bridge_max_dist = max(0.0, float(odom_bridge_max_dist))
        self.odom_bridge_max_std = max(0.38, float(odom_bridge_max_std))
        self.odom_bridge_min_inl = max(0.25, float(odom_bridge_min_inl))
        self.odom_bridge_vel_gate = max(0.05, float(odom_bridge_vel_gate))
        self.lidar_window_scans = max(1, int(lidar_window_scans))
        self.use_fusion_ekf = bool(use_fusion_ekf)
        self.visual_stale_s = max(0.5, float(visual_stale_s))
        self.allow_vio = bool(allow_vio)
        self.allow_lidar = bool(allow_lidar)
        self.log = log

        # EKF state
        self.ekf_att_t = None
        self.ekf_roll = 0.0
        self.ekf_pitch = 0.0
        self.ekf_yaw = None
        self.ekf_tilt_deg = 0.0
        self.ekf_yaw_rate = 0.0
        self.gyro_t = None
        self.gyro_yaw = 0.0
        self.gyro_bias = 0.0
        self.gyro_buf = collections.deque(maxlen=400)
        self._gyro_bias_ref = None
        self.yaw_anchor = None
        self.ekf_lpos_t = None
        self.ekf_pos = None      # [x, y, z] NED
        self.ekf_vel = None      # [vx, vy, vz] NED
        self.ekf_hagl = 0.0
        self.ekf_hagl_valid = False
        self.ekf_xy_valid = False
        # (t, x, y, z, vx, vy, vz, roll, pitch, yaw, hagl)
        self.ekf_buf = collections.deque(maxlen=400)
        self._ekf_ts_idx = []
        self._tilt_pt = _PrefixTiltTracker(maxlen=self.ekf_buf.maxlen or 400)
        self.ekf_rst_prev = None
        self.ekf_rst_counts = {"xy": 0, "vxy": 0, "hdg": 0}
        self.last_xy_rst_t = None
        self.armed = True            # last word of the FC; True while it has said nothing
        self.new_ekf = 0             # the FC started again: 1 = seen while armed, 2 = the maps have to be searched again
        self._lpos_seen = None       # (reset counters, x, y) of the last sample
        self._low_n = 0              # samples in a row with a fallen counter
        self.frame_n = 0             # EKF frame steps > FRAME_STEP_M, see frame_at()
        self._frame_steps = collections.deque(maxlen=8)   # (last sample before, first sample after)

        # RC sticks
        self.rc_t = None
        self.xy_sticks_centred = True
        self.sticks_centred = True
        self._prev_yaw_inplace = False

        # Lidar map -> EKF NED rigid 2D transform: (tx, ty, dyaw)
        # Map pose (mx, my, myaw) in NWU/FLU converts to NED-handed (mx, -my, -myaw), then:
        #   p_ned = rot2(dyaw) @ [mx, -my] + [tx, ty]
        #   yaw_ned = wrap(-myaw + dyaw)
        self.map_to_ekf = None
        self.lidar_cand_init = None  # previous candidate fix waiting for 2-fix confirmation
        self.lidar_cand_relock = None
        self.lidar_cand_r2 = None    # (t, cross_err, err_yaw, u_ned) 2-fix confirmation for bounded rank-2 aid
        self.lidar_lost = True
        self.lidar_rej = 0
        self.lidar_fix = None        # dict with t, x, y, yaw, rank, inl, n, ekf_vx, ekf_vy, ekf_yaw
        self.lidar_last_good_err = None  # (t, dx, dy, dyaw) for outlier check
        self.lidar_prior_err_cap = 0.45  # max |lidar_last_good_err| fed back into ICP prior (prevents corridor slide)
        self._lidar_prior_allow = (0.0, self.lidar_prior_err_cap)  # (t_ref, allowed_cap_m) decays after large relocks
        self._lidar_err_hist = collections.deque(maxlen=40)  # [(t, ex_err, ey_err, lx, ly, ex, ey)]
        self._lidar_slide_rej = 0
        self._last_belly_vel = None  # (t, vf, vr, ed, sd_f, sd_r, ekf_yaw) for yaw-turn blink bridge & spike guard
        self._last_belly_ned = None  # (t, vx_n, vy_e) latest valid body->NED belly velocity for odom vel-gate
        self.lidar_odom_fix = None   # LocalSubmapOdom fallback fix during VIO+map blackouts
        self.lidar_last_r3_t = None
        self.lidar_last_r3_xy = None
        self.lidar_n_raw = None
        self.lidar_superscan_n = None
        self._lidar_odom_prev = None
        self._odom_ever_anchored = False
        self.lo_void_n = 0
        self._lo_bad_consec = 0
        self._lo_vel_bad_consec = 0
        self._lo_ok_consec = 0
        self._lo_bounds_expired = False
        self._lo_none_since = -1e18
        self._lo_prev_pos_std = None
        self._lo_max_sig = 0.0
        self._lo_last_age_s = None
        self.submap_relock_n = 0
        self.fusion_ekf = FusionEKF()
        self.visual_reloc_n = 0
        self.visual_reloc_last_t = None
        self.visual_reloc_fix = None
        self.lidar_stats = {"ok": 0, "rej": 0, "low_rank": 0, "relocks": 0}

        # VIO state
        self.feats = {}              # "msckf"/"slam" -> (t, count)
        self.vio_sessions = 0
        self._vio_align_epoch = 0
        self.vio_last_stamp = None
        self.vio_prev_pL = None
        self.vio_prev_yaw_L = None
        self.vio_prev_vel = None
        self.vio_t_session = None
        self.vio_R_al = None         # 3x3 rot_z aligning FRD VIO -> EKF NED
        self.vio_off = None          # [ox, oy, oz] NED
        self.vio_sig_hist = []       # [(stamp, sigma)]
        self.vio_xwin = collections.deque(maxlen=200)  # [(stamp, vx, vy, ex, ey)]
        self.vio_ywin = collections.deque(maxlen=200)  # [(stamp, vyaw, eyaw, gyaw)]
        self.vio_yalign_times = collections.deque(maxlen=8)
        self.vio_yramp_until = -1e18
        self.vio_yramp_reason = "yramp"
        self.vio_q_low = True
        self.vio_t_q_ok = None
        self.vio_reanchor_pending = False  # wait 1 clean follow-up frame after a jump
        self.vio_need_reanchor = False
        self.vio_state = None        # dict with stamp, t_rx, x, y, yaw, q, why, usable
        self.vio_last_pub_stamp = -1e18
        self.vio_reanchors = 0
        self._drift_t = None         # on_lidar_drift
        self.belly_drift = False     # --belly-drift
        self.belly_drift_w = 0.6     # share of the belly speed; 21 flights: 0.5-0.75 are equally good
        self._bdrift = None          # [t, smoothed belly - VIO speed north, east]
        self.belly_moved = 0.0       # m, how far it has moved VIO's anchor
        self.drift_v = 0.10          # m/s: VIO drifts 2.5 m per 40 m = 0.04 m/s at 0.7 m/s (2026-12-22)
        self.drift_max = 3.0         # m: further apart, one of the two is wrong and we cannot tell which
        self.drift_err, self.drift_moved = 0.0, 0.0
        self.drift_stat = {}         # answer -> scans since the last 5 s report line
        self.vio_vel_buf = collections.deque(maxlen=60)   # [(stamp, px, py)] in NED for smoothed velocity
        self.vio_vel_hist = collections.deque(maxlen=100)  # [(stamp, vx_n, vy_e)] for 1 s + 2 s F=ma comparison
        self.vio_vel_ned = None      # (stamp, vx_n, vy_e)
        self.vio_vel_tmid = None     # midpoint timestamp of differentiated vio_vel_ned (for tilt lag comp)
        self.vio_last_acc = 0.0
        self.ekf_vel_suspect_until = -1e18
        self._ekf_recover_since = None
        self._was_ekf_suspect = False
        self._early_of_t = -1e18
        self.last_ekf_phys_err = None
        self.last_vio_phys_err = None
        self.last_ekf_phys_err_2s = None
        self.last_vio_phys_err_2s = None
        self.ekf_poison_events = 0
        self.vio_vel_sent = 0
        # Wave-4 Statistical FDI: lag-free 2D Directional Vector CUSUM + 3-Mode Bayesian IMM [M0, M1, M2]
        self._fdi_last_t = None
        self._vc_gx = 0.0
        self._vc_gy = 0.0
        self._vc_active = False
        self.imm_mu = [0.98, 0.01, 0.01]  # [M0_nom_wind, M1_ekf_poison, M2_vio_runaway]
        self._imm_w = [0.0, 0.0]
        self._imm_Pw = 0.25
        self._imm_bof = [0.0, 0.0]
        self._imm_Pof = 0.09
        self._imm_bvio = [0.0, 0.0]
        self._imm_Pvio = 0.09
        self._imm_active = False
        self.imm_m2_events = 0
        self._imm_m2_prev = False
        # Online world-NED hover wind/trim acceleration bias [ax_n, ay_e] (m/s^2, capped +-2.0 m/s^2 / ~11.5 deg)
        # so CG/board level trim (log80/85) AND sustained horizontal wind across yaw turns (RT-06b/c/d) never
        # falsely trip ekf_phys_err or blind ekf_pois. _tilt_bias_b mirrors the body-frame projection for telemetry.
        self._wind_ned = [0.0, 0.0]
        self._wind_t = None
        self._wind_n = 0
        self._tilt_bias_b = [0.0, 0.0]
        self._tilt_bias_t = None
        self._tilt_bias_n = 0

        # Supervisor publishing state
        self.active_source = "none"
        self._r2_using_vio = False
        self._lo_prev_rank = 3
        self._last_r2_uned = [1.0, 0.0]
        self._last_none_log_t = None
        self.corr_xy = [0.0, 0.0]    # p_ref - p_pub (unpaid offset in NED)
        self.corr_yaw = 0.0          # wrap(yaw_ref - yaw_pub)
        self.last_pub_t = None
        self.last_good_source_t = None
        self._last_vel_aid_t = -1e18
        self.last_pub_stamp = -1e18
        self.last_pub_xy = None
        self.last_pub_yaw = None
        self.last_ekf_xy = None
        self.last_ekf_yaw = None
        self.hover_hold = False
        self.hover_since = None
        self.reanchors = 0
        self.pub_count = 0
        self.last_out = None
        # Landing hold (see set_land_hold): published position frozen at the latch while landing low
        self.land_hold = False
        self.land_latch = None
        self.land_max_lead = 0.6
        self.land_v = 0.6
        self.pos_std_land = 0.35
        self.auto_nav = False
        self._prev_hover_calm = False

    def set_land_hold(self, on):
        """Landing hold, set by the publish loop from the FC's nav state, land detector and rangefinder (Land below
        0.5 m, or ground contact after a flight). log145 (2026-12-12): at touchdown a -1.2 m/s2 bump started the EKF
        sliding at 0.5 m/s while the drone sat still (belly video 0.01 m). VIO stayed right, but its quality dip and
        the VIO-vs-EKF drift gate re-anchored it onto the EKF, and holdover sent the EKF's own position: EV followed
        the slide and the console read 1.78 m from home (1.04 m of it fake). Now, while it holds, the published
        position stays where it was when the hold began (no VIO, lidar or EKF-following holdover). If the EKF
        slides, EV pulls it back (lead up to land_max_lead 0.6 m, at land_v 0.6 m/s, pos_std 0.35 m: test ratio
        ~0.3, inside PX4's gate). Pending lidar corrections are not paid down there: moving the EKF during the
        last 0.5 m would move the drone off the spot the pilot chose."""
        on = bool(on)
        if not on:
            self.land_latch = None
        self.land_hold = on

    # ---- EKF & RC inputs ----

    def _fdi_reset(self):
        """Reset sequential Vector CUSUM + 3-Mode IMM FDI internal states (e.g. clock jump or VIO restart)."""
        self._fdi_last_t = None
        self._vc_gx = 0.0
        self._vc_gy = 0.0
        self._vc_active = False
        self.imm_mu = [0.98, 0.01, 0.01]
        self._imm_w = [0.0, 0.0]
        self._imm_Pw = 0.25
        self._imm_bof = [0.0, 0.0]
        self._imm_Pof = 0.09
        self._imm_bvio = [0.0, 0.0]
        self._imm_Pvio = 0.09
        self._imm_active = False
        self._imm_m2_prev = False

    def _on_clock_jump_back(self, new_t=None):
        """Reset timestamp-indexed buffers & latches after a backward clock step so ekf_at/gyro/timers never stall."""
        self.ekf_buf.clear()
        self._ekf_ts_idx.clear()
        self._tilt_pt.clear()
        if new_t is None or (self.gyro_buf and self.gyro_buf[-1][0] > new_t + 0.1):
            self.gyro_buf.clear()
            self.gyro_t = None
            self._gyro_bias_ref = None
            self.yaw_anchor = None
        if new_t is None or (self.ekf_att_t is not None and self.ekf_att_t > new_t + 0.1):
            self.ekf_att_t = None
        self.last_xy_rst_t = None
        self.ekf_vel_suspect_until = -1e18
        self._ekf_recover_since = None
        self._was_ekf_suspect = False
        self._early_of_t = -1e18
        self._fdi_reset()
        self._wind_t = None
        self._tilt_bias_t = None
        self.vio_yramp_until = -1e18
        self.vio_xwin.clear()
        self.vio_ywin.clear()
        self.vio_yalign_times.clear()
        self.vio_vel_buf.clear()
        self.vio_vel_hist.clear()
        self.vio_sig_hist = []
        self.vio_vel_ned = None
        self.vio_vel_tmid = None
        self.last_vio_phys_err = None
        self.last_ekf_phys_err_2s = None
        self.last_vio_phys_err_2s = None
        self.lidar_last_good_err = None
        self.lidar_cand_init = None
        self.lidar_cand_relock = None
        self.lidar_cand_r2 = None
        self._lidar_err_hist.clear()
        self._lidar_slide_rej = 0
        self._lidar_prior_allow = (0.0, self.lidar_prior_err_cap)
        self._last_belly_vel = None
        self._last_belly_ned = None
        self.lidar_odom_fix = None
        self.lidar_last_r3_t = None
        self.lidar_last_r3_xy = None
        self._lidar_odom_prev = None
        self._odom_ever_anchored = False
        self._lo_bad_consec = 0
        self._lo_vel_bad_consec = 0
        self._lo_ok_consec = 0
        self._lo_bounds_expired = False
        self._lo_none_since = -1e18
        self._lo_prev_pos_std = None
        self._lo_max_sig = 0.0
        self._lo_last_age_s = None
        self.visual_reloc_fix = None
        self.fusion_ekf.reset(keep_belly_cal=True)
        self.last_pub_stamp = -1e18
        self.last_pub_t = None
        self.last_good_source_t = None
        self._last_vel_aid_t = -1e18
        self.hover_since = None
        self.hover_hold = False

    def on_ekf_att(self, t, q_wxyz):
        if not math.isfinite(float(t)):
            return
        try:
            w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
        except (TypeError, ValueError, IndexError):
            return
        if not (math.isfinite(w) and math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return
        if (w * w + x * x + y * y + z * z) < 1e-12:
            return
        roll, pitch, yaw = rpy_from_q_wxyz(w, x, y, z)
        if not (math.isfinite(roll) and math.isfinite(pitch) and math.isfinite(yaw)):
            return
        if self.ekf_att_t is not None and self.ekf_yaw is not None:
            dt = t - self.ekf_att_t
            if 0.002 < dt < 0.5 and (self.gyro_t is None or t - self.gyro_t > 0.2):
                yr = wrap_pi(yaw - self.ekf_yaw) / dt
                if math.isfinite(yr):
                    prev_yr = self.ekf_yaw_rate if math.isfinite(self.ekf_yaw_rate) else 0.0
                    self.ekf_yaw_rate = 0.3 * yr + 0.7 * prev_yr
        self.ekf_att_t = t
        self.ekf_roll = roll
        self.ekf_pitch = pitch
        self.ekf_yaw = yaw
        self.ekf_tilt_deg = tilt_deg_from_q_wxyz(w, x, y, z)

    def on_ekf_gyro(self, t, d_yaw, yaw_rate=0.0):
        if not (math.isfinite(float(t)) and math.isfinite(float(d_yaw)) and math.isfinite(float(yaw_rate))):
            return
        if self.gyro_buf and t < self.gyro_buf[-1][0] - 0.1:
            self.gyro_buf.clear()
            self.gyro_t = None
            self._gyro_bias_ref = None
            self.yaw_anchor = None
        elif self.gyro_buf and t < self.gyro_buf[-1][0]:
            return
        if self.gyro_t is not None:
            dt = t - self.gyro_t
            if 0.0 < dt < GYRO_GAP_MAX_S + 0.1:   # long ones: yaw_over_gap() filled them
                self.gyro_yaw += float(d_yaw) - self.gyro_bias * dt
                prev_yr = self.ekf_yaw_rate if math.isfinite(self.ekf_yaw_rate) else 0.0
                self.ekf_yaw_rate = 0.3 * float(yaw_rate) + 0.7 * prev_yr
        self.gyro_t = t
        self.gyro_buf.append((t, self.gyro_yaw))
        if (not self.lidar_lost and self.lidar_fix is not None
                and abs(t - self.lidar_fix["t"]) < 0.5
                and abs(yaw_rate) < math.radians(5.0)
                and self.lidar_fix["rank"] == 3):
            lyaw = self.lidar_fix["yaw"]
            if self._gyro_bias_ref is None:
                self._gyro_bias_ref = (t, lyaw, self.gyro_yaw)
            else:
                dt_b = t - self._gyro_bias_ref[0]
                if dt_b >= 3.0:
                    d_l = wrap_pi(lyaw - self._gyro_bias_ref[1])
                    d_g = self.gyro_yaw - self._gyro_bias_ref[2]
                    bias_err = (d_g - d_l) / dt_b
                    b_lim = math.radians(2.0)
                    self.gyro_bias = max(-b_lim, min(b_lim, self.gyro_bias + 0.1 * bias_err))
                    self._gyro_bias_ref = (t, lyaw, self.gyro_yaw)
        else:
            self._gyro_bias_ref = None

    def gyro_yaw_at(self, t):
        bl = self.gyro_buf
        if not bl:
            return None
        if len(bl) == 1:
            return bl[0][1] if abs(t - bl[0][0]) <= 0.35 else None
        if t <= bl[0][0]:
            return bl[0][1] if (bl[0][0] - t) <= 0.25 else None
        if t >= bl[-1][0]:
            dt = t - bl[-1][0]
            if dt > 0.35:
                return None
            return bl[-1][1] + (self.ekf_yaw_rate - self.gyro_bias) * min(dt, 0.10)
        lo, hi = 0, len(bl) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if bl[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        b0, b1 = bl[lo], bl[hi]
        f = (t - b0[0]) / max(b1[0] - b0[0], 1e-6)
        return b0[1] + f * (b1[1] - b0[1])

    def scan_yaw_rate_ned(self, t_start, scan_time):
        """Average NED yaw rate (rad/s) over [t_start, t_start + scan_time] for lidar scan deskew."""
        if not (math.isfinite(scan_time) and scan_time > 0.01):
            return 0.0
        gy0 = self.gyro_yaw_at(t_start)
        gy1 = self.gyro_yaw_at(t_start + scan_time)
        if gy0 is not None and gy1 is not None:
            wz = (gy1 - gy0) / float(scan_time)
            if math.isfinite(wz):
                return wz
        return float(self.ekf_yaw_rate) if math.isfinite(self.ekf_yaw_rate) else 0.0

    def _gyro_pred_yaw(self, t):
        if self.yaw_anchor is None:
            return None
        dt = t - self.yaw_anchor[0]
        if dt < -0.10 or dt > 30.0:
            return None
        gy = self.gyro_yaw_at(t)
        if gy is None:
            return None
        return wrap_pi(self.yaw_anchor[1] + (gy - self.yaw_anchor[2]))

    def _check_new_ekf(self, t, x, y, rst):
        """Has the FC started again? Its reset counters then fall back, or its position jumps > 2 m with the counter unchanged. In 97 flight
        logs (187 min armed, 82 disarmings) neither happened once. The old map lock would pull the new EKF, and the drone with it, by up to 4 m.
        Armed, a jump alone is only logged: PX4 counts every reset, so it is a hole in the data, and the lock is still right."""
        seen, ok = self._lpos_seen, math.isfinite(x) and math.isfinite(y)
        if seen is None:
            self._lpos_seen = (rst, x, y) if ok else None
            return
        self._lpos_seen = (rst, x, y) if ok else (rst, seen[1], seen[2])     # invalid positions too: they drift, but they do not jump
        low = any(b < a and not (a > 200 and b < 56) for a, b in zip(seen[0], rst))      # 255 -> 0 is no restart
        self._low_n = self._low_n + 1 if low else 0
        if self.armed and 0 < self._low_n < 3:      # one late sample must not cost the lock in flight
            self._lpos_seen = seen
            return
        jump = math.hypot(x - seen[1], y - seen[2]) if ok and rst[0] == seen[0][0] else 0.0
        if not low and jump <= 2.0:
            return
        what = "reset counters %s -> %s, position jump %.1f m" % (seen[0], rst, jump)
        if self.armed and not low:
            print("pos_supervisor: EKF position jumped while armed (%s): map lock kept" % what, flush=True)
            return
        print("pos_supervisor: the FC started again (%s): map lock dropped%s" % (
            what, ", ARMED: maps are searched again after disarming" if self.armed else ", searching the maps again"), flush=True)
        t0 = self.ekf_lpos_t
        self._on_clock_jump_back()       # every buffer holds the old frame
        self.drop_map_lock()
        self.land_latch = None
        self.lo_void_n += 1
        self.ekf_rst_counts["xy"] += 1
        self._frame_step(t0, t)
        self.new_ekf = 1 if self.armed else 2

    def _frame_step(self, t0, t1):
        self.frame_n += 1
        self._frame_steps.append((t1 if t0 is None else t0, t1))

    def frame_at(self, t):
        """Number of the EKF frame ekf_at(t) is in, None between the two samples of a step (there it mixes both). Scans arrive 0.2-0.4 s
        old, so the frame of now is the wrong one for them."""
        n = self.frame_n
        for t0, t1 in reversed(self._frame_steps):
            if t >= t1:
                break
            if t > t0:
                return None
            n -= 1
        return n

    def _carry_lidar_odom(self, t, x, y):
        """EKF position reset to (x, y): the lidar odometry fix for the time after it, or None if the reset was not ours."""
        f = self.lidar_odom_fix
        if (f is None or self.active_source != "lidar_odom" or self.last_pub_xy is None or self.last_pub_t is None
                or not -0.1 <= t - self.last_pub_t <= 0.5 or self.ekf_pos is None
                or math.hypot(x - self.last_pub_xy[0], y - self.last_pub_xy[1]) > 0.5):
            return None
        return dict(f, ekf_x=f["ekf_x"] + x - self.ekf_pos[0], ekf_y=f["ekf_y"] + y - self.ekf_pos[1],
                    xy_rst=self.ekf_rst_counts["xy"], carried=True)

    def on_ekf_lpos(self, t, x, y, z, vx, vy, vz, hagl=NAN, hagl_valid=False, xy_valid=True,
                    xy_rst=0, vxy_rst=0, hdg_rst=0):
        if not math.isfinite(float(t)):
            return
        if self.ekf_buf and t < self.ekf_buf[-1][0] - 0.1:
            self._on_clock_jump_back(new_t=t)
        elif self.ekf_buf and t < self.ekf_buf[-1][0]:
            return
        self.ekf_xy_valid = bool(xy_valid and math.isfinite(x) and math.isfinite(y))
        if hagl_valid and math.isfinite(hagl):
            self.ekf_hagl = float(hagl)
            self.ekf_hagl_valid = True
        elif math.isfinite(z):
            self.ekf_hagl = max(0.0, -float(z))
            self.ekf_hagl_valid = False
        self._check_new_ekf(t, x, y, (int(xy_rst), int(vxy_rst), int(hdg_rst)))
        if not self.ekf_xy_valid:
            return
        if self.ekf_rst_prev is not None:
            dt = t - self.ekf_lpos_t if self.ekf_lpos_t is not None else 0.0
            if hdg_rst != self.ekf_rst_prev[2] or (xy_rst != self.ekf_rst_prev[0] and math.hypot(
                    x - self.ekf_pos[0] - self.ekf_vel[0] * dt, y - self.ekf_pos[1] - self.ekf_vel[1] * dt) > FRAME_STEP_M):
                self._frame_step(self.ekf_lpos_t, t)
            if xy_rst != self.ekf_rst_prev[0]:
                self.ekf_rst_counts["xy"] += (xy_rst - self.ekf_rst_prev[0]) & 0xFF
                self.last_xy_rst_t = t
                # Pre-reset EKF coordinates in vio_xwin are no longer comparable to post-reset EKF
                self.vio_xwin.clear()
                # A reset onto what we just sent is PX4 taking up our own position again (startEvPosFusion after an
                # outage). It must not end the lidar odometry that sent it: with VIO blind nothing else could anchor it
                # again, and SITL 2026-12-23 stayed on "none" for 57 s, until the flight was given up.
                carried = self._carry_lidar_odom(t, float(x), float(y))
                self._odom_ever_anchored = carried is not None
                self.lo_void_n += int(carried is None)      # LocalSubmapOdom starts over only when this counts up
                self.lidar_odom_fix = carried
                self._lidar_odom_prev = None
                self._lo_bad_consec = 0
                self._lo_vel_bad_consec = 0
                self._lo_ok_consec = 0
                self._lo_bounds_expired = False
                self._lo_prev_pos_std = None
                self._lo_max_sig = 0.0
                self._lo_last_age_s = None
                self.fusion_ekf.reset(keep_belly_cal=True)
            if vxy_rst != self.ekf_rst_prev[1]:
                self.ekf_rst_counts["vxy"] += (vxy_rst - self.ekf_rst_prev[1]) & 0xFF
            if hdg_rst != self.ekf_rst_prev[2]:
                self.ekf_rst_counts["hdg"] += (hdg_rst - self.ekf_rst_prev[2]) & 0xFF
                self.fusion_ekf.reset(keep_belly_cal=True)
        self.ekf_rst_prev = (xy_rst, vxy_rst, hdg_rst)
        self.ekf_lpos_t = t
        self.ekf_pos = [float(x), float(y), float(z) if math.isfinite(z) else 0.0]
        self.ekf_vel = [float(vx) if math.isfinite(vx) else 0.0,
                        float(vy) if math.isfinite(vy) else 0.0,
                        float(vz) if math.isfinite(vz) else 0.0]
        yaw = self.ekf_yaw if self.ekf_yaw is not None else 0.0
        if self.ekf_yaw is not None and self.ekf_att_t is not None:
            gy_t = self.gyro_yaw_at(t)
            gy_a = self.gyro_yaw_at(self.ekf_att_t)
            if gy_t is not None and gy_a is not None:
                yaw = wrap_pi(self.ekf_yaw + (gy_t - gy_a))
        self.ekf_buf.append((t, self.ekf_pos[0], self.ekf_pos[1], self.ekf_pos[2],
                             self.ekf_vel[0], self.ekf_vel[1], self.ekf_vel[2],
                             self.ekf_roll, self.ekf_pitch, yaw, self.ekf_hagl))
        self._ekf_ts_idx.append(t)
        maxlen_e = self.ekf_buf.maxlen or 400
        if len(self._ekf_ts_idx) > maxlen_e:
            self._ekf_ts_idx.pop(0)
        self._tilt_pt.append(t, self.ekf_vel[0], self.ekf_vel[1],
                             self.ekf_roll, self.ekf_pitch, yaw, self.ekf_hagl)
        if self.ekf_yaw is not None:
            self.fusion_ekf.predict_fc(t, self.ekf_vel[0], self.ekf_vel[1], yaw,
                                       pos_ned=(self.ekf_pos[0], self.ekf_pos[1]))

    def _sync_ekf_index(self):
        """Rebuild timestamp/prefix-sum index only if a caller mutated ekf_buf directly."""
        bl = self.ekf_buf
        ts = self._ekf_ts_idx
        if len(ts) == len(bl) and (not bl or (ts[0] == bl[0][0] and ts[-1] == bl[-1][0])):
            return
        self._ekf_ts_idx = [b[0] for b in bl]
        self._tilt_pt.clear()
        for b in bl:
            self._tilt_pt.append(b[0], b[4], b[5], b[7], b[8], b[9], b[10])

    def on_rc(self, t, roll, pitch, yaw, throttle=0.0):
        if not (math.isfinite(float(t)) and math.isfinite(float(roll))
                and math.isfinite(float(pitch)) and math.isfinite(float(yaw))):
            return
        self.rc_t = float(t)
        self.xy_sticks_centred = (math.hypot(roll, pitch) < self.stick_dz)
        self.sticks_centred = (self.xy_sticks_centred and abs(yaw) < self.stick_dz)

    def ekf_at(self, t):
        """Interpolate EKF state (x, y, z, vx, vy, vz, roll, pitch, yaw, hagl) at timestamp t."""
        bl = self.ekf_buf
        if not bl:
            return None
        if len(bl) == 1:
            if abs(t - bl[0][0]) > 0.35:
                return None
            return bl[0][1:]
        if t <= bl[0][0]:
            if bl[0][0] - t > 0.25:
                return None
            b = bl[0]
            gy_t = self.gyro_yaw_at(t)
            gy_b = self.gyro_yaw_at(b[0])
            if gy_t is not None and gy_b is not None:
                return (b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], wrap_pi(b[9] + (gy_t - gy_b)), b[10])
            return b[1:]
        if t >= bl[-1][0]:
            dt = t - bl[-1][0]
            if dt > 0.35:
                return None
            b = bl[-1]
            gy_t = self.gyro_yaw_at(t)
            gy_b = self.gyro_yaw_at(b[0])
            if gy_t is not None and gy_b is not None:
                yaw_ext = wrap_pi(b[9] + (gy_t - gy_b))
            else:
                yaw_ext = wrap_pi(b[9] + self.ekf_yaw_rate * dt)
            return (b[1] + b[4] * dt, b[2] + b[5] * dt, b[3] + b[6] * dt,
                    b[4], b[5], b[6], b[7], b[8], yaw_ext, b[10])
        self._sync_ekf_index()
        hi = bisect.bisect_right(self._ekf_ts_idx, t)
        if hi >= len(bl):
            hi = len(bl) - 1
        lo = hi - 1
        b0, b1 = bl[lo], bl[hi]
        f = (t - b0[0]) / max(b1[0] - b0[0], 1e-6)
        r = wrap_pi(b0[7] + f * wrap_pi(b1[7] - b0[7]))
        p = wrap_pi(b0[8] + f * wrap_pi(b1[8] - b0[8]))
        y = wrap_pi(b0[9] + f * wrap_pi(b1[9] - b0[9]))
        return (b0[1] + f * (b1[1] - b0[1]), b0[2] + f * (b1[2] - b0[2]), b0[3] + f * (b1[3] - b0[3]),
                b0[4] + f * (b1[4] - b0[4]), b0[5] + f * (b1[5] - b0[5]), b0[6] + f * (b1[6] - b0[6]),
                r, p, y, b0[10] + f * (b1[10] - b0[10]))

    def raw_ekf_map_pose(self, ek):
        """Convert raw EKF NED state into map (FLU) coordinates WITHOUT lidar_last_good_err feedback."""
        if self.map_to_ekf is None or ek is None:
            return None
        tx, ty, dyaw = self.map_to_ekf
        rx, ry = rot2_xy(-dyaw, ek[0] - tx, ek[1] - ty)
        return np.array([rx, -ry, wrap_pi(-(ek[8] - dyaw))], float)

    def map_prior_from_ekf(self, t, default_init=(0.0, 0.0, 0.0)):
        """Return (prior_map_xyyaw, need_search, ekf_state) for scan matching at t."""
        ek = self.ekf_at(t)
        if ek is None:
            return None, True, None
        if self.map_to_ekf is None:
            return np.array(default_init, float), True, ek
        tx, ty, dyaw = self.map_to_ekf
        ex_p, ey_p, eyaw_p = ek[0], ek[1], ek[8]
        gap = (self.lidar_last_good_err is not None
               and (t - self.lidar_last_good_err[0]) > self.lidar_relock_gap_s)
        if not self.lidar_lost and self.lidar_last_good_err is not None and not gap:
            ex_off, ey_off = self.lidar_last_good_err[1], self.lidar_last_good_err[2]
            # In rank-2 corridor tracking, along-corridor error is unobservable: only feed cross-wall offset
            if (self.lidar_fix is not None and self.lidar_fix.get("rank") == 2
                    and self.lidar_fix.get("u_ned") is not None):
                unx, uny = self.lidar_fix["u_ned"]
                c_off = unx * ex_off + uny * ey_off
                ex_off, ey_off = unx * c_off, uny * c_off
            # Cap lidar_last_good_err feedback when EKF velocity is healthy to break corridor-slide snowballs
            # (log27 t=205-214 s), while preserving decaying headroom after legitimate large relocks (RT-03a)
            # so EKF (0.36 m/s) can absorb the drift without relock->drop thrashing.
            if t >= self.ekf_vel_suspect_until:
                dt_a = max(0.0, float(t) - self._lidar_prior_allow[0])
                eff_cap = max(self.lidar_prior_err_cap, self._lidar_prior_allow[1] - 0.25 * dt_a)
                off_n = math.hypot(ex_off, ey_off)
                if off_n > eff_cap > 0.0:
                    sc = eff_cap / off_n
                    ex_off *= sc
                    ey_off *= sc
            ex_p += ex_off
            ey_p += ey_off
            eyaw_p = wrap_pi(eyaw_p + self.lidar_last_good_err[3])
        # Inverse of p_ned = rot2(dyaw) @ [mx, -my] + [tx, ty], yaw_ned = -myaw + dyaw
        rx, ry = rot2_xy(-dyaw, ex_p - tx, ey_p - ty)
        mx, my = rx, -ry
        myaw = wrap_pi(-(eyaw_p - dyaw))
        need_search = bool(self.lidar_lost or gap or self.lidar_search_next)
        return np.array([mx, my, myaw], float), need_search, ek

    def map_prior_full(self, t):
        """Map pose at t with the whole last lidar correction, or None when map_prior_from_ekf() does not shorten it.

        Flight #17 (2026-12-23): 95 s without a map fix, then the map found the drone 3 times over home, 1.7 m from the EKF. The next
        scan started at most lidar_prior_err_cap (0.45 m) along that correction, missed the walls, and the lock was gone again. It
        landed 1.2-1.5 m beside the take-off spot (seen by the pilot). The cap stays; the caller tries both starts and the scan decides."""
        ek = self.ekf_at(t)
        g = self.lidar_last_good_err
        if (ek is None or g is None or self.map_to_ekf is None or self.lidar_lost or not 0.0 <= t - g[0] <= self.lidar_relock_gap_s
                or (self.lidar_fix or {}).get("rank") != 3 or math.hypot(g[1], g[2]) <= self.lidar_prior_err_cap):
            return None
        return self._ned_pose_to_map((ek[0] + g[1], ek[1] + g[2], wrap_pi(ek[8] + g[3])))

    # ---- Lidar scan-to-map input ----

    def _map_pose_to_ned(self, pose_map):
        tx, ty, dyaw = self.map_to_ekf
        nx, ny = rot2_xy(dyaw, float(pose_map[0]), -float(pose_map[1]))
        return nx + tx, ny + ty, wrap_pi(-float(pose_map[2]) + dyaw)

    def _ned_pose_to_map(self, pose_ned):
        tx, ty, dyaw = self.map_to_ekf
        rx, ry = rot2_xy(-dyaw, float(pose_ned[0]) - tx, float(pose_ned[1]) - ty)
        return np.array([rx, -ry, wrap_pi(-(float(pose_ned[2]) - dyaw))], dtype=float)

    def _clear_odom_bridge_state(self):
        self.lidar_odom_fix = None
        self._lidar_odom_prev = None
        self._lo_bad_consec = 0
        self._lo_vel_bad_consec = 0
        self._lo_ok_consec = 0
        self._lo_bounds_expired = False
        self._lo_prev_pos_std = None
        self._lo_max_sig = 0.0
        self._lo_last_age_s = None

    def on_lidar_fix(self, t_scan, pose_map, rank, inl, n_pts, now=None, u_perp=None, lxy=None, thr=None,
                     verified_partial_ok=False, verified_submap=False,
                     n_d10=None, inl_vis=None, pierce=None, med_res=None):
        """Process a scan-to-map ICP result (rank 3 full, or rank 2 corridor normal u_perp). Returns status.

        When verified_partial_ok=True (from _try_multihyp_icp after accept_partial_overlap), allows
        inl < lidar_min_inl provided rank == 3, n_d10 >= 14, inl_vis >= 0.65, pierce <= 0.20, med_res <= 0.075.
        When verified_submap=True (from on_submap_relock after relocalize_submap_to_global), promotes
        directly at t_scan without requiring inl >= 0.65 or a synthetic 2nd future-timestamp call
        (while still enforcing rank == 3, dxy <= 4.0 m, |err_yaw| <= relock_max_yaw, and lxy0 conditioning).
        """
        if not self.allow_lidar:
            return "disabled"
        if not math.isfinite(float(t_scan)):
            return "bad_fix"
        ek = self.ekf_at(t_scan)
        if ek is None:
            return "no_ekf"
        pose_ok = False
        if pose_map is not None:
            try:
                mx, my, myaw = float(pose_map[0]), float(pose_map[1]), float(pose_map[2])
                pose_ok = math.isfinite(mx) and math.isfinite(my) and math.isfinite(myaw)
            except (TypeError, ValueError, IndexError):
                pose_ok = False
        inl_f = float(inl) if inl is not None else NAN
        inl_ok = math.isfinite(inl_f) and inl_f >= self.lidar_min_inl
        allow_partial_r3 = False
        if verified_partial_ok and self.map_to_ekf is not None and pose_ok and rank == 3:
            try:
                nd10_f = float(n_d10) if n_d10 is not None else NAN
                iv_f = float(inl_vis) if inl_vis is not None else NAN
                pr_f = float(pierce) if pierce is not None else NAN
                mr_f = float(med_res) if med_res is not None else NAN
            except (TypeError, ValueError):
                nd10_f = iv_f = pr_f = mr_f = NAN
            allow_partial_r3 = (
                math.isfinite(inl_f) and inl_f > 0.0 and n_pts >= 14
                and math.isfinite(nd10_f) and nd10_f >= 14.0
                and math.isfinite(iv_f) and iv_f >= 0.65
                and math.isfinite(pr_f) and 0.0 <= pr_f <= 0.20
                and math.isfinite(mr_f) and 0.0 <= mr_f <= 0.075
            )
        allow_verified_submap = bool(
            verified_submap and self.map_to_ekf is not None and pose_ok and rank == 3
            and math.isfinite(inl_f) and 0.15 <= inl_f <= 1.0 and n_pts >= 24
        )
        u_perp_ok = False
        if u_perp is not None:
            try:
                up0, up1 = float(u_perp[0]), float(u_perp[1])
                u_perp_ok = math.isfinite(up0) and math.isfinite(up1) and math.hypot(up0, up1) > 1e-6
            except (TypeError, ValueError, IndexError):
                u_perp_ok = False
        r2_lxy1_ok = True
        if lxy is not None:
            try:
                l1 = float(lxy[1])
                r2_lxy1_ok = math.isfinite(l1) and l1 >= 10.0
            except (TypeError, ValueError, IndexError):
                r2_lxy1_ok = False
        # Allow valid rank-2 corridor constraints (including sparse n>=16 wall hits and bounded lateral-only
        # aid while lidar_lost=True during yaw turns as in log27 air_t=90-110 s), and allow high-confidence
        # sparse rank-3 scans (18 <= n < lidar_min_pts, inl >= 0.65, lxy0 >= 1.5*thr) ONLY while already locked
        # so sparse YDLIDAR S2 hallway scans (log31: 25-31 total rays) do not trigger false lidar_lost drops.
        r2_min_pts = min(self.lidar_min_pts, 16)
        allow_r2 = (
            self.map_to_ekf is not None
            and rank == 2
            and u_perp_ok
            and inl_ok
            and inl_f >= max(self.lidar_min_inl, 0.55)
            and n_pts >= r2_min_pts
            and r2_lxy1_ok
        )
        sparse_r3_min_pts = min(self.lidar_min_pts, 18)
        sparse_r3_cond_ok = False
        if lxy is not None and thr is not None:
            try:
                l0_f, thr_f = float(lxy[0]), float(thr)
                sparse_r3_cond_ok = (math.isfinite(l0_f) and math.isfinite(thr_f)
                                     and thr_f > 0.0 and l0_f >= self.lidar_relock_min_cond * thr_f)
            except (TypeError, ValueError, IndexError):
                sparse_r3_cond_ok = False
        is_gap_pre = (self.lidar_last_good_err is not None
                      and t_scan - self.lidar_last_good_err[0] > self.lidar_relock_gap_s)
        allow_sparse_r3 = (
            self.map_to_ekf is not None
            and not self.lidar_lost
            and not is_gap_pre
            and rank == 3
            and inl_ok
            and inl_f >= max(self.lidar_min_inl, 0.65)
            and n_pts >= sparse_r3_min_pts
            and sparse_r3_cond_ok
        )
        inl_ok_eff = bool(inl_ok or allow_partial_r3 or allow_verified_submap)
        if allow_r2:
            req_pts = r2_min_pts
        elif allow_partial_r3:
            req_pts = min(self.lidar_min_pts, 14)
        elif allow_verified_submap:
            req_pts = min(self.lidar_min_pts, 24)
        elif allow_sparse_r3:
            req_pts = sparse_r3_min_pts
        else:
            req_pts = self.lidar_min_pts
        if not pose_ok or (rank < 3 and not allow_r2) or not inl_ok_eff or n_pts < req_pts:
            if pose_ok and rank < 3:
                self.lidar_stats["low_rank"] += 1
            else:
                self.lidar_stats["rej"] += 1
            self.lidar_rej += 1
            if not pose_ok or rank == 3:
                self.lidar_search_next = True
            if self.lidar_rej >= self.lidar_rej_lost:
                self.lidar_lost = True
                self.lidar_cand_relock = None
                self._lidar_err_hist.clear()
                self._lidar_slide_rej = 0
            return "low_rank" if (pose_ok and rank < 3) else "bad_fix"

        inl = inl_f
        ex, ey, eyaw = ek[0], ek[1], ek[8]

        # First lock: require 2 consecutive consistent rank-3 fixes before anchoring map -> EKF
        if self.map_to_ekf is None:
            if n_pts < self.lidar_relock_min_pts or inl < max(self.lidar_min_inl, self.lidar_relock_min_inl):
                self.lidar_stats["rej"] += 1
                return "relock_sparse"
            if (lxy is not None and thr is not None
                    and math.isfinite(float(thr)) and float(thr) > 0.0
                    and float(lxy[0]) < self.lidar_relock_min_cond * float(thr)):
                self.lidar_stats["rej"] += 1
                return "relock_weak"
            dyaw = wrap_pi(eyaw - (-myaw))
            rx, ry = rot2_xy(dyaw, mx, -my)
            cand = (ex - rx, ey - ry, dyaw, t_scan)
            if self.lidar_cand_init is not None and 0.0 < t_scan - self.lidar_cand_init[3] < 1.5:
                dxy = math.hypot(cand[0] - self.lidar_cand_init[0], cand[1] - self.lidar_cand_init[1])
                da = abs(wrap_pi(cand[2] - self.lidar_cand_init[2]))
                if dxy < self.lidar_relock_max_dxy and da < self.lidar_relock_max_da:
                    self.map_to_ekf = (cand[0], cand[1], cand[2])
                    self.lidar_lost = False
                    self.lidar_rej = 0
                    self.lidar_cand_init = None
                    self.lidar_cand_r2 = None
                    self.lidar_search_next = False
                    self._lidar_err_hist.clear()
                    self._lidar_slide_rej = 0
                    lx, ly, lyaw = self._map_pose_to_ned((mx, my, myaw))
                    self.lidar_fix = {
                        "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
                        "rank": int(rank), "inl": float(inl), "n": int(n_pts),
                        "ekf_x": ex, "ekf_y": ey, "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
                        "gyaw": self.gyro_yaw_at(t_scan), "xy_rst": self.ekf_rst_counts["xy"],
                        "u_ned": None,
                    }
                    self.lidar_last_good_err = (t_scan, lx - ex, ly - ey, wrap_pi(lyaw - eyaw))
                    self._lidar_prior_allow = (t_scan, max(self.lidar_prior_err_cap,
                                                           math.hypot(lx - ex, ly - ey) + 0.15))
                    self._lidar_err_hist.append((t_scan, lx - ex, ly - ey, lx, ly, ex, ey))
                    self.lidar_last_r3_t = t_scan
                    self.lidar_last_r3_xy = (lx, ly)
                    self._clear_odom_bridge_state()
                    self._odom_ever_anchored = True
                    self.fusion_ekf.on_lidar_r3(t_scan, (lx, ly), lyaw, self.pos_std_lidar,
                                                self.yaw_std_lidar, ekf_xy=(ex, ey), ekf_yaw=eyaw)
                    self.lidar_stats["ok"] += 1
                    return "init"
            self.lidar_cand_init = cand
            return "init_wait"

        lx, ly, lyaw = self._map_pose_to_ned((mx, my, myaw))
        err_x, err_y, err_yaw = lx - ex, ly - ey, wrap_pi(lyaw - eyaw)
        u_ned = None
        c_raw = 0.0
        if rank == 2 and u_perp is not None:
            unx, uny = rot2_xy(self.map_to_ekf[2], float(u_perp[0]), -float(u_perp[1]))
            un = math.hypot(unx, uny)
            if un > 1e-6:
                u_ned = (unx / un, uny / un)
                c_raw = u_ned[0] * err_x + u_ned[1] * err_y
                # Along-corridor error is unobservable on rank-2: evaluate outlier gate only across u_ned
                if self.lidar_last_good_err is not None:
                    prev_ex, prev_ey = self.lidar_last_good_err[1], self.lidar_last_good_err[2]
                    c_prev = u_ned[0] * prev_ex + u_ned[1] * prev_ey
                    err_x = prev_ex + u_ned[0] * (c_raw - c_prev)
                    err_y = prev_ey + u_ned[1] * (c_raw - c_prev)

        # Relocking after a loss or long gap: require 2 consecutive consistent rank-3 fixes,
        # OR verified dense submap relock (promotes directly at t_scan with rank=3/lxy0/dxy/yaw gates),
        # OR bounded 2-fix lateral-only rank-2 aid (never aliases along corridor; keeps lidar_lost=True
        # until a full rank-3 relock restores 2D lock).
        is_gap = (self.lidar_last_good_err is not None
                  and t_scan - self.lidar_last_good_err[0] > self.lidar_relock_gap_s)
        if self.lidar_lost or is_gap:
            if rank == 2 and u_ned is not None:
                if abs(c_raw) > 1.0 or abs(err_yaw) > math.radians(15.0):
                    self.lidar_stats["low_rank"] += 1
                    self.lidar_cand_r2 = None
                    return "low_rank"
                if self.lidar_cand_r2 is not None and 0.0 < t_scan - self.lidar_cand_r2[0] < 1.5:
                    pc, pyaw, pu = self.lidar_cand_r2[1], self.lidar_cand_r2[2], self.lidar_cand_r2[3]
                    dot_u = u_ned[0] * pu[0] + u_ned[1] * pu[1]
                    sgn = 1.0 if dot_u >= 0.0 else -1.0
                    if (abs(dot_u) > 0.85 and abs(c_raw - sgn * pc) < 0.25
                            and abs(wrap_pi(err_yaw - pyaw)) < math.radians(6.0)):
                        # Pure cross-wall fix anchored to EKF along the corridor (zero along-corridor slide)
                        self.lidar_fix = {
                            "t": t_scan, "x": ex + u_ned[0] * c_raw, "y": ey + u_ned[1] * c_raw, "yaw": lyaw,
                            "rank": 2, "inl": float(inl), "n": int(n_pts),
                            "ekf_x": ex, "ekf_y": ey, "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
                            "gyaw": self.gyro_yaw_at(t_scan), "xy_rst": self.ekf_rst_counts["xy"],
                            "u_ned": u_ned, "r2_aid": True,
                        }
                        self.lidar_cand_r2 = (t_scan, c_raw, err_yaw, u_ned)
                        self.lidar_stats["ok"] += 1
                        return "r2_aid"
                self.lidar_cand_r2 = (t_scan, c_raw, err_yaw, u_ned)
                return "r2_wait"
            if rank < 3:
                self.lidar_stats["low_rank"] += 1
                return "low_rank"
            if (not allow_verified_submap and not allow_partial_r3
                    and (n_pts < self.lidar_relock_min_pts or inl < max(self.lidar_min_inl, self.lidar_relock_min_inl))):
                self.lidar_stats["rej"] += 1
                return "relock_sparse"
            if (lxy is not None and thr is not None
                    and math.isfinite(float(thr)) and float(thr) > 0.0
                    and float(lxy[0]) < self.lidar_relock_min_cond * float(thr)):
                self.lidar_stats["rej"] += 1
                return "relock_weak"
            if math.hypot(err_x, err_y) > 4.0:
                self.lidar_stats["rej"] += 1
                return "relock_far"
            if abs(err_yaw) > math.radians(self.lidar_relock_max_yaw_deg):
                self.lidar_stats["rej"] += 1
                return "relock_yaw"
            promote_relock = allow_verified_submap
            if not promote_relock and self.lidar_cand_relock is not None and 0.0 < t_scan - self.lidar_cand_relock[0] < 1.5:
                dxy = math.hypot(err_x - self.lidar_cand_relock[1], err_y - self.lidar_cand_relock[2])
                da = abs(wrap_pi(err_yaw - self.lidar_cand_relock[3]))
                if dxy < self.lidar_relock_max_dxy and da < self.lidar_relock_max_da:
                    promote_relock = True
            if promote_relock:
                if self._relock_is_other_bay(t_scan, err_x, err_y, ex, ey) and not allow_verified_submap:
                    # the map was laid down in the wrong place, the drone did not move: put the map right, keep the position
                    dyaw = wrap_pi(eyaw - (-myaw))
                    rx, ry = rot2_xy(dyaw, mx, -my)
                    self.map_to_ekf = (ex - rx, ey - ry, dyaw)
                    lx, ly, lyaw = self._map_pose_to_ned((mx, my, myaw))
                    err_x, err_y, err_yaw = lx - ex, ly - ey, wrap_pi(lyaw - eyaw)
                    self.map_moves += 1
                self.lidar_lost = False
                self.lidar_rej = 0
                self.lidar_cand_relock = None
                self.lidar_cand_r2 = None
                self.lidar_search_next = False
                self._lidar_err_hist.clear()
                self._lidar_slide_rej = 0
                self.lidar_fix = {
                    "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
                    "rank": int(rank), "inl": float(inl), "n": int(n_pts),
                    "ekf_x": ex, "ekf_y": ey, "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
                    "gyaw": self.gyro_yaw_at(t_scan), "xy_rst": self.ekf_rst_counts["xy"],
                    "u_ned": None,
                    "partial_overlap": bool(allow_partial_r3 and inl < self.lidar_min_inl),
                }
                self.lidar_last_good_err = (t_scan, err_x, err_y, err_yaw)
                l0_strong = (max(15.0, 3.0 * float(thr))
                             if (thr is not None and math.isfinite(float(thr)) and float(thr) > 0.0)
                             else 15.0)
                strong_relock = (
                    (inl >= 0.85 and n_pts >= 36 or allow_verified_submap)
                    and lxy is not None
                    and math.isfinite(float(lxy[0])) and float(lxy[0]) >= l0_strong
                )
                allow_r = (max(self.lidar_prior_err_cap, math.hypot(err_x, err_y) + 0.15)
                           if strong_relock else self.lidar_prior_err_cap)
                self._lidar_prior_allow = (t_scan, allow_r)
                self._lidar_err_hist.append((t_scan, err_x, err_y, lx, ly, ex, ey))
                self.lidar_last_r3_t = t_scan
                self.lidar_last_r3_xy = (lx, ly)
                self._clear_odom_bridge_state()
                self._odom_ever_anchored = True
                self.fusion_ekf.on_lidar_r3(t_scan, (lx, ly), lyaw, self.pos_std_lidar,
                                            self.yaw_std_lidar, ekf_xy=(ex, ey), ekf_yaw=eyaw)
                self.lidar_stats["ok"] += 1
                self.lidar_stats["relocks"] += 1
                return "relock"
            self.lidar_cand_relock = (t_scan, err_x, err_y, err_yaw)
            return "relock_wait"

        # Normal tracking outlier gate: reject sudden single-scan error jump or unphysical yaw slip vs gyro
        # (in log85, walking bystanders pulled unconstrained ICP yaw by 39 deg while gyro was still)
        if self.lidar_last_good_err is not None:
            dt = max(t_scan - self.lidar_last_good_err[0], 0.05)
            d_err = math.hypot(err_x - self.lidar_last_good_err[1], err_y - self.lidar_last_good_err[2])
            d_yaw = abs(wrap_pi(err_yaw - self.lidar_last_good_err[3]))
            step_gate = max(self.lidar_max_step, 0.5 * dt)
            yaw_gate = max(math.radians(self.lidar_max_dyaw_deg), math.radians(self.lidar_max_dyaw_rate_deg) * dt)
            r2_exit_ok = False
            if (self.lidar_fix is not None and self.lidar_fix.get("rank") == 2 and rank == 3
                    and self.lidar_fix.get("u_ned") is not None):
                ux, uy = self.lidar_fix["u_ned"]
                d_cross = abs(ux * (err_x - self.lidar_last_good_err[1]) + uy * (err_y - self.lidar_last_good_err[2]))
                cond_ok = (lxy is None or thr is None or not math.isfinite(float(thr)) or float(thr) <= 0.0
                           or float(lxy[0]) >= self.lidar_relock_min_cond * float(thr))
                if inl >= 0.85 and n_pts >= 40 and cond_ok and d_cross <= step_gate and d_yaw <= yaw_gate and d_err <= 2.0:
                    r2_exit_ok = True
            if not r2_exit_ok and (d_err > step_gate or d_yaw > yaw_gate):
                self.lidar_rej += 1
                self.lidar_stats["rej"] += 1
                self.lidar_search_next = True
                if self.lidar_rej >= self.lidar_rej_lost:
                    self.lidar_lost = True
                    self.lidar_cand_relock = None
                    self._lidar_err_hist.clear()
                    self._lidar_slide_rej = 0
                return "outlier"

        # Corridor-slide & moving-bystander snowball guard (log27 t=30-32 s & t=205-214 s):
        # When EKF velocity is healthy (not ekf_vel_suspect), a locked rank-3 lidar fix must NOT
        # drift monotonically away from EKF by > 0.42 m over 0.8-3.0 s while |err| keeps growing.
        if (self.lidar_last_good_err is not None and self._lidar_err_hist
                and math.hypot(self.lidar_last_good_err[1] - self._lidar_err_hist[-1][1],
                               self.lidar_last_good_err[2] - self._lidar_err_hist[-1][2]) > 0.15):
            # Sync history if lidar_last_good_err was externally reset/re-anchored
            self._lidar_err_hist.clear()
            self._lidar_err_hist.append((
                self.lidar_last_good_err[0], self.lidar_last_good_err[1], self.lidar_last_good_err[2],
                lx, ly, ex, ey,
            ))
        l0_strong = (max(15.0, 3.0 * float(thr))
                     if (thr is not None and math.isfinite(float(thr)) and float(thr) > 0.0)
                     else 15.0)
        strong_2d_lock = (
            inl >= 0.85 and n_pts >= 36 and lxy is not None
            and math.isfinite(float(lxy[0])) and float(lxy[0]) >= l0_strong
        )
        if rank == 3 and not strong_2d_lock and t_scan >= self.ekf_vel_suspect_until and len(self._lidar_err_hist) >= 3:
            old = None
            for h in self._lidar_err_hist:
                dt_h = t_scan - h[0]
                if 0.8 <= dt_h <= 3.0:
                    old = h
                    break
            if old is not None:
                err_now_n = math.hypot(err_x, err_y)
                err_old_n = math.hypot(old[1], old[2])
                d_err_win = math.hypot(err_x - old[1], err_y - old[2])
                err_growth = err_now_n - err_old_n
                if err_now_n > 0.38 and d_err_win > 0.32 and err_growth > 0.24:
                    self._lidar_slide_rej += 1
                    self.lidar_rej += 1
                    self.lidar_stats["rej"] += 1
                    self.lidar_search_next = True
                    if self._lidar_slide_rej >= 2 or (err_now_n > 0.50 and inl < 0.80):
                        self.lidar_lost = True
                        self.lidar_cand_relock = None
                        self._lidar_err_hist.clear()
                        self._lidar_slide_rej = 0
                    return "slide_rej"

        self.lidar_rej = 0
        self._lidar_slide_rej = 0
        self.lidar_search_next = False
        self.lidar_cand_r2 = None
        self.lidar_fix = {
            "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
            "rank": int(rank), "inl": float(inl), "n": int(n_pts),
            "ekf_x": ex, "ekf_y": ey, "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
            "gyaw": self.gyro_yaw_at(t_scan), "xy_rst": self.ekf_rst_counts["xy"],
            "u_ned": u_ned,
            "sparse_r3": bool(allow_sparse_r3 and n_pts < self.lidar_min_pts),
            "partial_overlap": bool(allow_partial_r3 and inl < self.lidar_min_inl),
        }
        self.lidar_last_good_err = (t_scan, err_x, err_y, err_yaw)
        if rank == 3:
            dt_a = max(0.0, t_scan - self._lidar_prior_allow[0])
            decayed = max(self.lidar_prior_err_cap, self._lidar_prior_allow[1] - 0.25 * dt_a)
            err_n = math.hypot(err_x, err_y)
            if strong_2d_lock:
                # Rock-solid 2D static-wall lock can track legitimate EKF drift without prior snapping
                self._lidar_prior_allow = (t_scan, max(decayed, err_n + 0.15))
            else:
                # Weak/corridor lock: never grow allowed prior cap above decaying relock envelope
                self._lidar_prior_allow = (t_scan, min(decayed, max(self.lidar_prior_err_cap, err_n + 0.15)))
            self._lidar_err_hist.append((t_scan, err_x, err_y, lx, ly, ex, ey))
            while self._lidar_err_hist and (t_scan - self._lidar_err_hist[0][0]) > 4.0:
                self._lidar_err_hist.popleft()
            self.lidar_last_r3_t = t_scan
            self.lidar_last_r3_xy = (lx, ly)
            self._clear_odom_bridge_state()
            self._odom_ever_anchored = True
            self.fusion_ekf.on_lidar_r3(t_scan, (lx, ly), lyaw, self.pos_std_lidar,
                                        self.yaw_std_lidar, ekf_xy=(ex, ey), ekf_yaw=eyaw)
        elif rank == 2 and u_ned is not None:
            self.fusion_ekf.on_lidar_r2(t_scan, (lx, ly), lyaw, u_ned, self.pos_std_lidar,
                                        self.yaw_std_lidar, ekf_xy=(ex, ey), ekf_yaw=eyaw)
        self.lidar_stats["ok"] += 1
        return "ok"

    def _reckon(self, now, vf, vr):
        """Keep how far the EKF has moved away from the belly camera's speed added up (EKF heading)."""
        if self.ekf_pos is None or self.ekf_yaw is None or not math.isfinite(self.ekf_yaw):
            return
        c, si = math.cos(self.ekf_yaw), math.sin(self.ekf_yaw)
        vn, ve = c * vf - si * vr, si * vf + c * vr
        last = self._reck[-1] if self._reck else None
        if last is not None and (not 0.0 < now - last[0] <= 0.6 or last[5] != self.ekf_rst_counts["xy"]):
            self._reck.clear()          # a hole in the speed, or the EKF set its position anew: start again
            last = None
        if last is None:
            x, y = float(self.ekf_pos[0]), float(self.ekf_pos[1])
        else:
            x, y = last[3] + vn * (now - last[0]), last[4] + ve * (now - last[0])
        self._reck.append((now, float(self.ekf_pos[0]) - x, float(self.ekf_pos[1]) - y, x, y, self.ekf_rst_counts["xy"]))
        while self._reck and now - self._reck[0][0] > 30.0:
            self._reck.popleft()

    def _reck_drag(self, t, span):
        """(north, east) m the EKF was moved against dead reckoning in the last `span` s, None without unbroken speed that long."""
        if not self._reck or t - self._reck[-1][0] > 0.6 or t - self._reck[0][0] < span:
            return None
        old = next(h for h in self._reck if t - h[0] <= span)
        return self._reck[-1][1] - old[1], self._reck[-1][2] - old[2]

    def _relock_is_other_bay(self, t_scan, err_x, err_y, ex, ey):
        """True: this relock found another bay of the hall (or the first one was wrong), the drone itself was right.

        Flight #19.2 (2026-12-24): 0.5 s after a good fix the lock went 1.0 m east and took the position along; home was missed by 1.6 m.
        Both must hold:
          - further from the last good fix than the drone can have drifted since: 0.25 + 0.40 sqrt(m), the 90 % rule of
            offboard_exec.py, and at least lidar_relock_keep_m
          - dead reckoning agrees with the EKF over the last 15 s and not with the relock. The first test alone is wrong half the time:
            in #18.1 the EKF had been dragged 1.6 m off and the jump was the repair
        """
        g = self.lidar_last_good_err
        if self.lidar_relock_keep_m <= 0.0 or g is None or self.lidar_fix is None or t_scan - g[0] > 10.0:
            return False
        way = math.hypot(ex - self.lidar_fix["ekf_x"], ey - self.lidar_fix["ekf_y"]) + 0.3 * max(0.0, t_scan - g[0])
        if math.hypot(err_x - g[1], err_y - g[2]) <= max(self.lidar_relock_keep_m, 0.25 + 0.40 * math.sqrt(way)):
            return False
        d = self._reck_drag(t_scan, 15.0)
        return d is not None and math.hypot(*d) < 0.40 and math.hypot(d[0] + err_x, d[1] + err_y) > math.hypot(*d) + 0.40

    def drop_map_lock(self):
        """Forget where the map is (a wrong first lock). The next two agreeing scans anchor it again at the current EKF
        position, so the position sent to the FC does not jump."""
        self.map_to_ekf = None
        self.lidar_fix = None
        self.lidar_last_good_err = None
        self.lidar_cand_init = self.lidar_cand_relock = self.lidar_cand_r2 = None
        self.lidar_lost = False
        self.lidar_rej = 0
        self.lidar_search_next = False
        self.lidar_last_r3_t = self.lidar_last_r3_xy = None
        self._lidar_err_hist.clear()
        self._lidar_slide_rej = 0

    def relock_verified(self, t_scan, pose_map, inl, n_pts):
        """A whole-map check found the drone somewhere else than a proven lock says: the EKF drifted, the map did not
        move. Take the pose as a relock (4 m / yaw limits of on_lidar_fix still hold)."""
        self.lidar_lost = True
        self.lidar_cand_relock = None
        self._lidar_err_hist.clear()
        return self.on_submap_relock(t_scan, pose_map, 3, inl, n_pts)

    def on_submap_relock(self, t_scan, pose_map, rank, inl, n_pts, now=None, lxy=None, thr=None):
        """Apply a verified dense local-submap-to-global relocalization fix directly at t_scan."""
        if not self.allow_lidar or self.map_to_ekf is None or pose_map is None or int(rank) < 3:
            return "bad_fix"
        st = self.on_lidar_fix(
            t_scan, pose_map, int(rank), float(inl), int(n_pts),
            now=now, lxy=lxy, thr=thr, verified_submap=True,
        )
        if st in ("relock", "ok", "init"):
            self.submap_relock_n += 1
        return st

    def on_lidar_odom(self, t_scan, x_ned, y_ned, yaw_ned, sigma_xy, inl, n_pts, rank, age_s, dist_m,
                      now=None, u_perp=None, max_s=None, max_dist=None):
        """Process a LocalSubmapOdom scan-to-local-submap odometry fix (NED) for VIO+map blackout bridging.

        Supports rank-3 full 2D matches AND rank-2 corridor matches (when a valid NED wall-normal u_perp
        is provided; preserves perpendicular constraint while belly_vel constrains along-track). Strictly
        gated against EKF-suspect, low inliers, age/distance/std bounds, and cross-checked against belly_vel
        (or EKF velocity when belly is absent) so corridor slides never poison EV_pos.
        Transient 1-2 low_rank scans (or a single marginal vel_gate glitch <= 1.5x threshold) preserve the
        prior lidar_odom_fix so lidar_stale_s bridges them without lidar_odom <-> none thrashing (cleared
        after >= 3 consecutive low_rank, >= 2 consecutive vel_gate, severe vel_gate > 1.5x, or bounds).
        Once bounds expires (age/dist/sigma/offset), the bridge is latched terminal (_lo_bounds_expired)
        until global lidar, healthy VIO, or an EKF XY reset clears the bridge state.
        """
        lim_s = self.odom_bridge_max_s if max_s is None else float(max_s)       # LidarDrift brings its own, wider ones
        lim_d = self.odom_bridge_max_dist if max_dist is None else float(max_dist)
        if not self.allow_lidar or self.odom_bridge_max_s <= 0.0:
            self.lidar_odom_fix = None
            self._lo_bad_consec = 0
            self._lo_vel_bad_consec = 0
            self._lo_ok_consec = 0
            return "disabled"
        try:
            ts = float(t_scan)
            xn, yn, yawn = float(x_ned), float(y_ned), float(yaw_ned)
            sig = float(sigma_xy)
            inl_f = float(inl)
            n_i = int(n_pts)
            rk = int(rank)
            age = float(age_s)
            dist = float(dist_m)
            now_eff = ts if now is None else float(now)
        except (TypeError, ValueError):
            self.lidar_odom_fix = None
            self._lo_bad_consec = 0
            self._lo_vel_bad_consec = 0
            self._lo_ok_consec = 0
            return "bad_fix"
        if not (math.isfinite(ts) and math.isfinite(xn) and math.isfinite(yn) and math.isfinite(yawn)
                and math.isfinite(sig) and math.isfinite(inl_f) and math.isfinite(age)
                and math.isfinite(dist) and math.isfinite(now_eff)):
            self.lidar_odom_fix = None
            self._lo_bad_consec = 0
            self._lo_vel_bad_consec = 0
            self._lo_ok_consec = 0
            return "bad_fix"
        ek = self.ekf_at(ts)
        if ek is None:
            self.lidar_odom_fix = None
            self._lo_bad_consec = 0
            self._lo_vel_bad_consec = 0
            self._lo_ok_consec = 0
            return "no_ekf"
        if now_eff < self.ekf_vel_suspect_until:
            self.lidar_odom_fix = None
            self._lo_bad_consec = 0
            self._lo_vel_bad_consec = 0
            self._lo_ok_consec = 0
            return "ekf_suspect"

        # Enforce hard age/dist/std/offset bounds FIRST and latch terminal so expired bridges never resurrect
        if self._lo_bounds_expired:
            self.lidar_odom_fix = None
            self._lo_bad_consec = 0
            self._lo_vel_bad_consec = 0
            self._lo_ok_consec = 0
            return "bounds"
        if not (0.0 <= age <= lim_s
                and 0.0 <= dist <= lim_d
                and 0.0 < sig <= self.odom_bridge_max_std):
            self._lo_bounds_expired = True
            self.lidar_odom_fix = None
            self._lo_bad_consec = 0
            self._lo_vel_bad_consec = 0
            self._lo_ok_consec = 0
            return "bounds"
        if math.hypot(xn - ek[0], yn - ek[1]) > 8.0:
            self._lo_bounds_expired = True
            self.lidar_odom_fix = None
            self._lo_bad_consec = 0
            self._lo_vel_bad_consec = 0
            self._lo_ok_consec = 0
            return "bounds"

        u_ned = None
        low_rank_hit = False
        if rk == 2:
            if u_perp is not None:
                try:
                    ux, uy = float(u_perp[0]), float(u_perp[1])
                    un = math.hypot(ux, uy)
                    if math.isfinite(un) and un > 1e-6:
                        u_ned = (ux / un, uy / un)
                except (TypeError, ValueError, IndexError):
                    u_ned = None
            if u_ned is None or inl_f < max(self.odom_bridge_min_inl, 0.55) or n_i < 16:
                low_rank_hit = True
        elif rk < 3 or inl_f < self.odom_bridge_min_inl or n_i < 16:
            low_rank_hit = True

        if low_rank_hit:
            self._lo_bad_consec += 1
            self._lo_ok_consec = 0
            if self._lo_bad_consec >= 3:
                self.lidar_odom_fix = None
            return "low_rank"

        # Cross-sensor velocity consistency check (belly_vel primary if fresh <= 0.5 s, else EKF vel)
        belly_fresh = (self._last_belly_ned is not None and -0.1 <= (ts - self._last_belly_ned[0]) <= 0.5)
        belly_ok = False
        if self._lidar_odom_prev is not None:
            pt, px, py = self._lidar_odom_prev
            dt = ts - pt
            if 0.05 <= dt <= 1.5:
                vx_o = (xn - px) / dt
                vy_o = (yn - py) / dt
                if belly_fresh:
                    rvx, rvy = self._last_belly_ned[1], self._last_belly_ned[2]
                    base_g = max(self.odom_bridge_vel_gate, 0.30 + 0.25 * math.hypot(rvx, rvy))
                else:
                    rvx, rvy = ek[3], ek[4]
                    base_g = max(self.odom_bridge_vel_gate, 0.45 + 0.35 * math.hypot(rvx, rvy))
                if rk == 2 and u_ned is not None:
                    dv = abs(u_ned[0] * (vx_o - rvx) + u_ned[1] * (vy_o - rvy))
                else:
                    dv = math.hypot(vx_o - rvx, vy_o - rvy)
                # Allow <= 8 cm single-scan ICP jitter without false-rejecting at 6 Hz, while catching slides.
                # A single marginal glitch (<= 1.5x gate) is rejected without tearing down the bridge so
                # lidar_stale_s rides over 1-frame jitter; >= 2 consecutive or severe (> 1.5x) drops immediately.
                vel_thr = base_g + 0.08 / dt
                if dv > vel_thr:
                    self._lo_vel_bad_consec += 1
                    self._lo_ok_consec = 0
                    if self._lo_vel_bad_consec >= 2 or dv > 1.5 * vel_thr:
                        self.lidar_odom_fix = None
                        self._lo_bad_consec = 0
                    return "vel_gate"
                if belly_fresh and dv <= (0.30 + 0.08 / dt):
                    belly_ok = True
            elif dt < -0.10:
                self._lidar_odom_prev = None
        elif belly_fresh:
            belly_ok = True

        self._lo_bad_consec = 0
        self._lo_vel_bad_consec = 0
        self._lo_ok_consec += 1
        if self._lo_last_age_s is not None and age < self._lo_last_age_s - 0.5:
            self._lo_max_sig = 0.0
            self._lo_prev_pos_std = None
        self._lo_last_age_s = age
        sig_mono = min(self.odom_bridge_max_std, max(sig, self._lo_max_sig))
        self._lo_max_sig = sig_mono

        self._lidar_odom_prev = (ts, xn, yn)
        self.lidar_odom_fix = {
            "t": ts, "x": xn, "y": yn, "yaw": wrap_pi(yawn),
            "sigma_xy": sig_mono, "inl": inl_f, "n": n_i, "rank": rk,
            "u_ned": u_ned, "belly_ok": bool(belly_ok),
            "age_s": age, "dist_m": dist, "max_s": lim_s, "max_dist": lim_d,
            "ekf_x": ek[0], "ekf_y": ek[1], "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": ek[8],
            "gyaw": self.gyro_yaw_at(ts), "xy_rst": self.ekf_rst_counts["xy"],
        }
        if rk == 3:
            self.fusion_ekf.on_lidar_odom(ts, (xn, yn), wrap_pi(yawn), sig_mono, 0.22, age,
                                          ekf_xy=(ek[0], ek[1]), ekf_yaw=ek[8])
        elif rk == 2 and u_ned is not None:
            self.fusion_ekf.on_lidar_r2(ts, (xn, yn), wrap_pi(yawn), u_ned, max(0.45, sig_mono * 1.25), 0.25,
                                        ekf_xy=(ek[0], ek[1]), ekf_yaw=ek[8])
        return "ok"

    def odom_speeds(self, t):
        """Measured speeds near t for the lidar odometry, best first: [(v_north, v_east, std)]."""
        out = []
        b, v = self._last_belly_ned, self.vio_vel_ned
        if b is not None and abs(t - b[0]) <= 0.4:
            out.append((float(b[1]), float(b[2]), 0.20))
        if v is not None and abs(t - v[0]) <= 0.4 and self.vio_state is not None and self.vio_state.get("usable"):
            out.append((float(v[1]), float(v[2]), 0.20))
        return out

    def on_lidar_drift(self, t, x_ned, y_ned):
        """Move VIO's anchor slowly to where the lidar odometry says we are (<= drift_v m/s), only while VIO is the source.
        VIO keeps all its own checks; this only takes its slow drift out."""
        t_prev, self._drift_t = self._drift_t, float(t)
        vs, ek = self.vio_state, self.ekf_at(t)
        if (self.active_source != "vio" or vs is None or not vs.get("usable") or self.vio_off is None or ek is None
                or t_prev is None or not 0.0 < t - t_prev <= 0.5 or abs(t - vs["stamp"]) > 0.4):
            return "idle"
        ev = self.ekf_at(vs["stamp"])
        if ev is None:
            return "idle"
        ex = float(x_ned) - (vs["x"] + ek[0] - ev[0])
        ey = float(y_ned) - (vs["y"] + ek[1] - ev[1])
        n = math.hypot(ex, ey)
        self.drift_err = n
        if not math.isfinite(n) or n > self.drift_max:
            return "far"
        k = min(1.0, self.drift_v * (t - t_prev) / max(n, 1e-6), 0.5 * (t - t_prev))
        self.vio_off[0] += k * ex
        self.vio_off[1] += k * ey
        self.drift_moved += k * n
        return "ok"

    def on_belly_drift(self, t):
        """VIO is the position source: let its position run at 0.4 x its own speed + 0.6 x the belly camera's. Moves VIO's anchor by the
        smoothed difference (1 s), <= drift_v m/s. PX4 gets both already, but there a position always wins over a speed in the long run."""
        old, b, v, vs = self._bdrift, self._last_belly_ned, self.vio_vel_ned, self.vio_state
        if (not self.belly_drift or self.active_source != "vio" or self.land_hold or self.vio_off is None or b is None or v is None
                or vs is None or not vs.get("usable") or abs(t - b[0]) > 0.15 or abs(t - v[0]) > 0.4):
            self._bdrift = None
            return "idle"
        dn, de = float(b[1]) - float(v[1]), float(b[2]) - float(v[2])
        if not math.hypot(dn, de) <= 0.25 + 0.25 * math.hypot(float(v[1]), float(v[2])):  # one of them is wrong, not known which
            return "disagree"
        if old is None or not 0.0 < t - old[0] <= 0.5:
            self._bdrift = [float(t), 0.0, 0.0]
            return "start"
        dt = t - old[0]
        k = min(1.0, dt / 1.0)
        fn, fe = old[1] + k * (dn - old[1]), old[2] + k * (de - old[2])
        self._bdrift = [float(t), fn, fe]
        mx, my = limited(self.belly_drift_w * fn, self.belly_drift_w * fe, self.drift_v)
        self.vio_off[0] += mx * dt
        self.vio_off[1] += my * dt
        self.belly_moved += math.hypot(mx, my) * dt
        return "ok"

    def on_visual_reloc(self, t, x_map, y_map, yaw_map, std_xy=0.15, std_yaw=0.06,
                        n_inliers=30, source="xfeat_ir", now=None, frame="ned"):
        """Process a verified XFeat visual relocalization fix (forward IR or belly breadcrumb).

        Enforces staleness 0.0 <= now - t <= visual_stale_s (2.0 s), finite bounded coordinates,
        and NED frame check/conversion (frame='ned'|'map'|'map_flu'|'flu').
        Feeds FusionEKF (Student-t/Huber + SE(2) PCM-Reset). When --fusion-ekf is active, smoothly
        corrects EV_pos via corr_xy/corr_yaw respecting v_nudge <= 0.05 m/s, max_lead <= 0.25 m, reset_counter=0.
        """
        try:
            ts = float(t)
            xm, ym, ym_yaw_raw = float(x_map), float(y_map), float(yaw_map)
            sxy = float(std_xy)
            syaw = float(std_yaw)
            n_inl = int(n_inliers)
        except (TypeError, ValueError):
            return "bad_fix"
        if not (math.isfinite(ts) and math.isfinite(xm) and math.isfinite(ym) and math.isfinite(ym_yaw_raw)
                and math.isfinite(sxy) and math.isfinite(syaw)
                and abs(xm) <= 1e4 and abs(ym) <= 1e4 and abs(ym_yaw_raw) <= 1e6
                and 1e-4 < sxy <= 10.0 and 1e-4 < syaw <= 1.5 and n_inl >= 15):
            return "bad_fix"
        ym_yaw = wrap_pi(ym_yaw_raw)
        if now is not None:
            try:
                now_f = float(now)
            except (TypeError, ValueError):
                return "bad_fix"
            if not math.isfinite(now_f) or not (0.0 <= (now_f - ts) <= self.visual_stale_s):
                return "stale"
        fr = str(frame).lower()
        if fr == "ned":
            xn, yn, yawn = xm, ym, ym_yaw
        elif fr in ("map", "map_flu"):
            if self.map_to_ekf is None:
                return "no_map"
            xn, yn, yawn = self._map_pose_to_ned((xm, ym, ym_yaw))
        elif fr == "flu":
            xn, yn, yawn = xm, -ym, wrap_pi(-ym_yaw)
        else:
            return "bad_frame"
        if not (math.isfinite(xn) and math.isfinite(yn) and math.isfinite(yawn)):
            return "bad_fix"
        ek = self.ekf_at(ts)
        if ek is None:
            if (self.ekf_pos is not None and self.ekf_yaw is not None
                    and self.ekf_lpos_t is not None and abs(ts - self.ekf_lpos_t) <= 0.5):
                ek = (self.ekf_pos[0], self.ekf_pos[1], self.ekf_pos[2],
                      self.ekf_vel[0], self.ekf_vel[1], self.ekf_vel[2],
                      self.ekf_roll, self.ekf_pitch, self.ekf_yaw, self.ekf_hagl)
            else:
                return "no_ekf"
        res = self.fusion_ekf.on_visual_reloc(
            ts, (xn, yn), yawn, sxy, syaw, n_inl, source=str(source),
            ekf_xy=(ek[0], ek[1]), ekf_yaw=ek[8],
        )
        if not (res["accepted"] or res["pcm_reset"]):
            return "outlier"
        self.visual_reloc_n += 1
        self.visual_reloc_last_t = ts
        self._odom_ever_anchored = True
        self.visual_reloc_fix = {
            "t": ts, "x": xn, "y": yn, "yaw": yawn,
            "std_xy": sxy, "std_yaw": syaw, "n_inliers": n_inl, "source": str(source),
            "ekf_x": ek[0], "ekf_y": ek[1], "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": ek[8],
            "gyaw": self.gyro_yaw_at(ts), "xy_rst": self.ekf_rst_counts["xy"],
        }
        return "pcm_reset" if res["pcm_reset"] else "ok"

    # ---- VIO input ----

    def on_features(self, kind, count, now):
        try:
            nf = float(now)
            cf = float(count)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(nf) and math.isfinite(cf)):
            return
        self.feats[kind] = (nf, max(0, int(cf)))

    def vio_n_feat(self, now):
        """Return fresh OpenVINS total feature count (msckf + slam) within 1.0 s of now, or None."""
        try:
            nf = float(now)
        except (TypeError, ValueError):
            return None
        if not self.feats or not math.isfinite(nf):
            return None
        fresh = [c for (t, c) in self.feats.values() if -0.5 <= (nf - t) < 1.0]
        return int(sum(fresh)) if fresh else 0

    def _align_vio(self, p_L, R_BL, stamp, now, target_xy=None, target_yaw=None, clear_xwin=True, clear_vel=True):
        ek = self.ekf_at(stamp)
        if ek is None:
            if self.ekf_pos is None or self.ekf_yaw is None:
                return False
            ex, ey, ez, eyaw = self.ekf_pos[0], self.ekf_pos[1], self.ekf_pos[2], self.ekf_yaw
        else:
            ex, ey, ez, eyaw = ek[0], ek[1], ek[2], ek[8]
        if target_xy is not None:
            ex, ey = target_xy[0], target_xy[1]
        if target_yaw is not None:
            eyaw = target_yaw
        if self.vio_R_al is None and target_xy is None and target_yaw is None:
            self.vio_t_session = stamp
        old_al_yaw = yaw_of(self.vio_R_al) if self.vio_R_al is not None else None
        new_al_yaw = wrap_pi(eyaw - yaw_of(R_BL))
        self.vio_R_al = rot_z(new_al_yaw)
        if old_al_yaw is None or abs(wrap_pi(new_al_yaw - old_al_yaw)) > 1e-6:
            self._vio_align_epoch += 1
        rp = matvec(self.vio_R_al, p_L)
        self.vio_off = [ex - rp[0], ey - rp[1], ez - rp[2]]
        self.vio_ywin.clear()
        if clear_xwin:
            self.vio_xwin.clear()
            self.vio_yalign_times.clear()
            self.vio_yramp_until = -1e18
            if clear_vel:
                self.vio_vel_buf.clear()
                self.vio_vel_hist.clear()
                self.vio_vel_ned = None
                self.vio_vel_tmid = None
                self.last_vio_phys_err = None
                self.last_vio_phys_err_2s = None
                self._fdi_reset()
            elif old_al_yaw is not None and abs(wrap_pi(new_al_yaw - old_al_yaw)) > math.radians(2.0):
                # NED velocity history was rotated by old vio_R_al; clear to avoid a 1 s F=ma transient
                self.vio_vel_hist.clear()
                self.last_vio_phys_err = None
                self.last_vio_phys_err_2s = None
                self._fdi_reset()
        return True

    def ekf_tilt_dv(self, t0, t1, min_span=0.28, use_bias=True):
        """Integrate tilt-predicted NED velocity change over [t0, t1] from ekf_buf while airborne.
        Uses O(log N) bisect + O(1) prefix sums (~9x faster on Nano), strictly clamped/interpolated
        onto [t0, t1], and subtracts the online world-NED hover wind/trim bias when use_bias=True.
        Returns (dvx_tilt_nodrag, dvy_tilt_nodrag, dvx_ekf, dvy_ekf, vmx_ekf, vmy_ekf, span) or None."""
        self._sync_ekf_index()
        return self._tilt_pt.ekf_tilt_dv(
            float(t0), float(t1), self._wind_ned[0], self._wind_ned[1],
            min_span=min_span, use_bias=use_bias,
        )

    def _update_tilt_bias(self, stamp, vx_n, vy_e, ek):
        """Slowly learn world-NED hover wind/trim tilt acceleration bias during steady near-hover flight.
        Speed-gated (<= 0.35 m/s) so steady cruise fuselage drag never corrupts hover bias (RT-06a),
        world-NED framed so sustained horizontal wind stays accurate across 180 deg yaw turns (RT-06b/c/d,
        up to +-2.0 m/s^2 / ~11.5 deg), and resets on sign reversal (e.g. body-frame CG trim after yaw)."""
        if ek is None or stamp < self.ekf_vel_suspect_until:
            return
        if ek[9] < 0.35 or abs(ek[6]) > 0.22 or abs(ek[7]) > 0.22:
            return
        if math.hypot(ek[3], ek[4]) > 0.35:
            return
        if self._wind_t is not None and (stamp - self._wind_t) < 0.08:
            return
        min_sp = 0.35 if self._wind_n < 5 else 0.50
        raw = self.ekf_tilt_dv(stamp - 1.0, stamp, min_span=min_sp, use_bias=False)
        if raw is None:
            return
        dvx_t, dvy_t, dvx_e, dvy_e, vmx_e, vmy_e, span = raw
        # Only adapt during steady near-hover (low mean speed, small velocity change, small yaw rotation)
        if math.hypot(vmx_e, vmy_e) > 0.35 or math.hypot(dvx_e, dvy_e) > 0.22:
            return
        ek0 = self.ekf_at(stamp - span)
        if ek0 is None or abs(wrap_pi(ek[8] - ek0[8])) > 0.35:
            return
        # If VIO velocity is available, require tight agreement with EKF (and no growing EKF-vs-VIO F=ma
        # gap) so stealth early OF aliasing (e.g. Mode 1 +0.06 m/s pull) can never corrupt hover wind bias!
        if vx_n is not None and vy_e is not None:
            if math.hypot(vx_n - ek[3], vy_e - ek[4]) > 0.06:
                return
            if (self.last_ekf_phys_err is not None and self.last_vio_phys_err is not None
                    and (self.last_ekf_phys_err - self.last_vio_phys_err) > 0.06):
                return
        # Raw bias residual in world NED: a_tilt_raw - a_actual = (dv_t - dv_e - drag_cd*v*span) / span
        cd = self.drag_cd
        b_wx = (dvx_t - dvx_e - cd * vmx_e * span) / span
        b_wy = (dvy_t - dvy_e - cd * vmy_e * span) / span
        if math.hypot(b_wx, b_wy) > 2.2:
            return
        dt_u = (stamp - self._wind_t) if self._wind_t is not None else 0.20
        self._wind_t = stamp
        self._tilt_bias_t = stamp
        # If stored NED bias strongly opposes new hover measurement (e.g. rigid body-frame CG trim
        # reversed in world NED after yawing 180 deg), clear bias instead of keeping stale opposite trim.
        if (b_wx * self._wind_ned[0] + b_wy * self._wind_ned[1]) < -0.05:
            self._wind_ned = [0.0, 0.0]
            self._wind_n = 0
            self._tilt_bias_b = [0.0, 0.0]
            self._tilt_bias_n = 0
            return
        # Fast initial lock during first ~0.5-1.5 s of steady hover, then slow drift tracking (tau=6 s)
        # so pre-alias tilt drift (log25) is never absorbed prematurely.
        if self._wind_n < 3:
            a = 0.55
        else:
            tau = 0.6 if self._wind_n < 15 else 6.0
            a = min(0.35, max(0.02, dt_u / (tau + max(dt_u, 1e-3))))
        lim = 2.0
        self._wind_ned[0] = max(-lim, min(lim, self._wind_ned[0] + a * (b_wx - self._wind_ned[0])))
        self._wind_ned[1] = max(-lim, min(lim, self._wind_ned[1] + a * (b_wy - self._wind_ned[1])))
        self._wind_n += 1
        # Keep body-frame mirror synchronized for diagnostics and legacy callers
        cy, sy = math.cos(ek[8]), math.sin(ek[8])
        self._tilt_bias_b = [cy * self._wind_ned[0] + sy * self._wind_ned[1],
                             -sy * self._wind_ned[0] + cy * self._wind_ned[1]]
        self._tilt_bias_n = self._wind_n

    def _vio_vel_from_buf(self, stamp, p_L):
        """Smoothed NED horizontal velocity from vio_vel_buf (stored in continuous local p_L frame)."""
        if len(self.vio_vel_buf) < 2 or self.vio_R_al is None:
            return None
        best = None
        for e in self.vio_vel_buf:
            dt_v = stamp - e[0]
            if 0.10 <= dt_v <= 0.30:
                if best is None or abs(dt_v - 0.18) < abs((stamp - best[0]) - 0.18):
                    best = e
        if best is None:
            e0 = self.vio_vel_buf[0]
            if 0.10 <= stamp - e0[0] <= 0.45:
                best = e0
        if best is None:
            return None
        dt_v = stamp - best[0]
        v_ned = matvec(self.vio_R_al, [(p_L[0] - best[1]) / dt_v, (p_L[1] - best[2]) / dt_v, 0.0])
        self.vio_vel_tmid = stamp - 0.5 * dt_v
        return (v_ned[0], v_ned[1])

    def _compute_2d_residuals(self, stamp, vx_n, vy_e, ek, win_s=1.0):
        """Return lag-free 2D F=ma physics residual vectors (rex, rey, rvx, rvy, dvx_diff, dvy_diff, span).
        Evaluates EKF residual r_E right up to current `stamp` (eliminating the ~90 ms vio_vel_tmid lag)
        while computing v_diff = v_ekf(t_v_now) - v_vio(t_v_now) time-aligned at t_v_now to avoid spurious
        tilt extrapolation on sharp wind-gust steps."""
        if (ek is None or vx_n is None or vy_e is None or len(self.vio_vel_hist) < 2
                or not (math.isfinite(float(stamp)) and math.isfinite(float(vx_n)) and math.isfinite(float(vy_e))
                        and math.isfinite(float(ek[3])) and math.isfinite(float(ek[4])))):
            return None
        cd = self.drag_cd
        t_v_now = self.vio_vel_tmid if self.vio_vel_tmid is not None else stamp
        v0 = None
        lo_dt = max(0.18, 0.55 * win_s)
        hi_dt = max(0.70, 1.45 * win_s)
        for e in self.vio_vel_hist:
            dt_h = t_v_now - e[0]
            if lo_dt <= dt_h <= hi_dt:
                if v0 is None or abs(dt_h - win_s) < abs((t_v_now - v0[0]) - win_s):
                    v0 = e
        if v0 is None:
            return None
        dt_req = t_v_now - v0[0]
        res_v = self.ekf_tilt_dv(v0[0], t_v_now, min_span=min(0.16, 0.75 * dt_req))
        if res_v is None:
            return None
        dvx_tv, dvy_tv, _, _, _, _, span_v = res_v
        if span_v < 0.75 * dt_req:
            return None
        res_e = self.ekf_tilt_dv(stamp - span_v, stamp, min_span=min(0.16, 0.75 * span_v))
        if res_e is None:
            return None
        dvx_te, dvy_te, dvx_e, dvy_e, vmx_e, vmy_e, span_e = res_e
        vmx_v = 0.5 * (v0[1] + vx_n)
        vmy_v = 0.5 * (v0[2] + vy_e)
        rex = dvx_e - (dvx_te - cd * vmx_e * span_e)
        rey = dvy_e - (dvy_te - cd * vmy_e * span_e)
        rvx = (vx_n - v0[1]) - (dvx_tv - cd * vmx_v * span_v)
        rvy = (vy_e - v0[2]) - (dvy_tv - cd * vmy_v * span_v)
        ek_mid = self.ekf_at(t_v_now)
        if ek_mid is not None and math.isfinite(float(ek_mid[3])) and math.isfinite(float(ek_mid[4])):
            dvx_diff = ek_mid[3] - vx_n
            dvy_diff = ek_mid[4] - vy_e
        else:
            dvx_diff = ek[3] - vx_n
            dvy_diff = ek[4] - vy_e
        if not (math.isfinite(rex) and math.isfinite(rey) and math.isfinite(rvx) and math.isfinite(rvy)
                and math.isfinite(dvx_diff) and math.isfinite(dvy_diff) and math.isfinite(span_e)):
            return None
        return (rex, rey, rvx, rvy, dvx_diff, dvy_diff, span_e)

    def _step_vector_cusum(self, dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span):
        """2D Directional Vector CUSUM (Basseville & Nikiforov 1993) on wind-invariant differential
        acceleration (r_E - r_V)/span weighted by physics attribution (~23 us/tick)."""
        ep2 = rex * rex + rey * rey
        vp2 = rvx * rvx + rvy * rvy
        vd = math.hypot(dvx_d, dvy_d)
        w_attr = max(0.0, min(1.0, (ep2 - 1.35 * vp2) / (ep2 + vp2 + 0.004)))
        vp = math.sqrt(vp2)
        if vp > 0.26 and ep2 < 2.5 * vp2:
            w_attr = 0.0
        inv_s = 1.0 / max(span, 0.25)
        afx = (rex - rvx) * inv_s * w_attr
        afy = (rey - rvy) * inv_s * w_attr
        af_mag = math.hypot(afx, afy)
        k_drift = 0.055
        if af_mag > k_drift and vd >= 0.07:
            sc = (af_mag - k_drift) / af_mag
            self._vc_gx += afx * sc * dt
            self._vc_gy += afy * sc * dt
        else:
            decay = math.exp(-dt / 0.50)
            self._vc_gx *= decay
            self._vc_gy *= decay
        g_norm = math.hypot(self._vc_gx, self._vc_gy)
        if g_norm > 0.80:
            s_c = 0.80 / g_norm
            self._vc_gx *= s_c
            self._vc_gy *= s_c
            g_norm = 0.80
        cos_dir = ((self._vc_gx * dvx_d + self._vc_gy * dvy_d) / max(g_norm * vd, 1e-6)) if (g_norm > 1e-4 and vd > 1e-4) else 0.0
        if g_norm >= 0.085 and vd >= 0.11 and cos_dir > 0.35:
            self._vc_active = True
        elif self._vc_active:
            if vp <= 0.24 and vd >= 0.20:
                self._vc_active = True
            elif g_norm < 0.04 and vd < 0.16:
                self._vc_active = False
        return self._vc_active

    def _step_imm_3mode(self, dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span):
        """3-Mode Bayesian IMM Estimator (Blom & Bar-Shalom 1988) isolating M0 (Nominal+Wind),
        M1 (EKF/OF Poison), and M2 (VIO Runaway) in ~15 us/tick."""
        dt = max(0.02, min(0.25, dt))
        inv_s = 1.0 / max(span, 0.25)
        ae_x, ae_y = rex * inv_s, rey * inv_s
        av_x, av_y = rvx * inv_s, rvy * inv_s

        P = (
            (0.975, 0.0125, 0.0125),
            (0.035, 0.960,  0.005),
            (0.035, 0.005,  0.960),
        )
        mu = self.imm_mu
        c_bar = [
            P[0][0] * mu[0] + P[1][0] * mu[1] + P[2][0] * mu[2],
            P[0][1] * mu[0] + P[1][1] * mu[1] + P[2][1] * mu[2],
            P[0][2] * mu[0] + P[1][2] * mu[1] + P[2][2] * mu[2],
        ]

        Pw_pred = min(1.5, self._imm_Pw + 0.55 * dt)
        R_a = 0.16 * 0.16
        R_d0 = 0.085 * 0.085
        a_avg_x, a_avg_y = 0.5 * (ae_x + av_x), 0.5 * (ae_y + av_y)
        S_w0 = Pw_pred + 0.5 * R_a
        nu_w0_x, nu_w0_y = a_avg_x - self._imm_w[0], a_avg_y - self._imm_w[1]
        Kw0 = Pw_pred / S_w0
        w0_new = [max(-2.5, min(2.5, self._imm_w[0] + Kw0 * nu_w0_x)),
                  max(-2.5, min(2.5, self._imm_w[1] + Kw0 * nu_w0_y))]
        Pw0_new = (1.0 - Kw0) * Pw_pred
        da_x, da_y = ae_x - av_x, ae_y - av_y
        beta = 0.35
        nll0 = (
            beta * (math.log(S_w0) + 0.5 * (nu_w0_x ** 2 + nu_w0_y ** 2) / S_w0)
            + beta * (math.log(2.0 * R_a) + 0.5 * (da_x ** 2 + da_y ** 2) / (2.0 * R_a))
            + 0.45 * (math.log(R_d0) + 0.5 * (dvx_d ** 2 + dvy_d ** 2) / R_d0)
        )

        Pof_pred = min(4.0, self._imm_Pof + 1.2 * dt)
        R_d1 = 0.12 * 0.12
        S_of = Pof_pred + R_d1
        nu_of_x, nu_of_y = dvx_d - self._imm_bof[0], dvy_d - self._imm_bof[1]
        Kof = Pof_pred / S_of
        bof_new = [max(-4.0, min(4.0, self._imm_bof[0] + Kof * nu_of_x)),
                   max(-4.0, min(4.0, self._imm_bof[1] + Kof * nu_of_y))]
        Pof_new = (1.0 - Kof) * Pof_pred
        S_v1 = Pw_pred + R_a
        nu_v1_x, nu_v1_y = av_x - self._imm_w[0], av_y - self._imm_w[1]
        R_a_fault = 1.20 * 1.20
        S_e1 = Pw_pred + R_a_fault
        nu_e1_x, nu_e1_y = ae_x - self._imm_w[0], ae_y - self._imm_w[1]
        vd = math.hypot(dvx_d, dvy_d)
        ep_a = math.hypot(ae_x - self._imm_w[0], ae_y - self._imm_w[1])
        vp_a = math.hypot(av_x - self._imm_w[0], av_y - self._imm_w[1])
        m1_pen = (1.4 if vd < 0.09 else 0.0) + (1.8 if (vp_a > ep_a and not self._imm_active) else 0.0)
        nll1 = (
            beta * (math.log(S_v1) + 0.5 * (nu_v1_x ** 2 + nu_v1_y ** 2) / S_v1)
            + beta * (math.log(S_e1) + 0.5 * (nu_e1_x ** 2 + nu_e1_y ** 2) / S_e1)
            + 0.45 * (math.log(S_of) + 0.5 * (nu_of_x ** 2 + nu_of_y ** 2) / S_of)
            + m1_pen
        )

        Pvio_pred = min(4.0, self._imm_Pvio + 1.2 * dt)
        S_vio = Pvio_pred + R_d1
        nu_bv_x, nu_bv_y = (-dvx_d) - self._imm_bvio[0], (-dvy_d) - self._imm_bvio[1]
        Kvio = Pvio_pred / S_vio
        bvio_new = [max(-4.0, min(4.0, self._imm_bvio[0] + Kvio * nu_bv_x)),
                    max(-4.0, min(4.0, self._imm_bvio[1] + Kvio * nu_bv_y))]
        Pvio_new = (1.0 - Kvio) * Pvio_pred
        S_e2 = Pw_pred + R_a
        nu_e2_x, nu_e2_y = ae_x - self._imm_w[0], ae_y - self._imm_w[1]
        S_v2 = Pw_pred + R_a_fault
        nu_v2_x, nu_v2_y = av_x - self._imm_w[0], av_y - self._imm_w[1]
        m2_pen = (1.4 if vd < 0.09 else 0.0) + (1.8 if (ep_a > vp_a and not self._imm_m2_prev) else 0.0)
        nll2 = (
            beta * (math.log(S_e2) + 0.5 * (nu_e2_x ** 2 + nu_e2_y ** 2) / S_e2)
            + beta * (math.log(S_v2) + 0.5 * (nu_v2_x ** 2 + nu_v2_y ** 2) / S_v2)
            + 0.45 * (math.log(S_vio) + 0.5 * (nu_bv_x ** 2 + nu_bv_y ** 2) / S_vio)
            + m2_pen
        )

        log_p = [
            math.log(max(c_bar[0], 1e-9)) - nll0,
            math.log(max(c_bar[1], 1e-9)) - nll1,
            math.log(max(c_bar[2], 1e-9)) - nll2,
        ]
        m_max = max(log_p)
        ws = [math.exp(lp - m_max) for lp in log_p]
        ws_sum = ws[0] + ws[1] + ws[2]
        mu_new = [max(1e-4, w / ws_sum) for w in ws]
        s_mu = mu_new[0] + mu_new[1] + mu_new[2]
        self.imm_mu = [m / s_mu for m in mu_new]

        if self.imm_mu[0] > 0.50:
            self._imm_w = w0_new
            self._imm_Pw = Pw0_new
        else:
            self._imm_Pw = min(1.5, self._imm_Pw + 0.05 * dt)
        if self.imm_mu[1] > 0.20:
            self._imm_bof, self._imm_Pof = bof_new, Pof_new
        else:
            d0 = math.exp(-dt / 0.35)
            self._imm_bof = [self._imm_bof[0] * d0, self._imm_bof[1] * d0]
            self._imm_Pof = 0.09
        if self.imm_mu[2] > 0.20:
            self._imm_bvio, self._imm_Pvio = bvio_new, Pvio_new
        else:
            d0 = math.exp(-dt / 0.35)
            self._imm_bvio = [self._imm_bvio[0] * d0, self._imm_bvio[1] * d0]
            self._imm_Pvio = 0.09

        m2_now = (self.imm_mu[2] > 0.80)
        if m2_now and not self._imm_m2_prev:
            self.imm_m2_events += 1
        self._imm_m2_prev = m2_now

        if self.imm_mu[1] >= 0.80 and vd >= 0.11:
            self._imm_active = True
        elif self._imm_active and (self.imm_mu[1] <= 0.25 and vd < 0.16):
            self._imm_active = False
        return self._imm_active

    def _check_ekf_poison(self, stamp, vx_n, vy_e, ek, px=None, py=None):
        """Evaluate lag-free F=ma tilt-physics consistency via 2D Directional Vector CUSUM + 3-Mode IMM.
        Cancels shared wind gusts via (r_E - r_V), cuts clean-flight FPs by -98%, detects stealth Mode-1
        OF aliasing, and isolates VIO runaways in IMM mode M2. Returns (ekf_suspect, ekf_phys_err, vio_phys_err)."""
        if self.ekf_phys_err_thr <= 0.0 or not math.isfinite(float(stamp)):
            return False, None, None
        if vx_n is not None and not math.isfinite(float(vx_n)):
            vx_n = None
        if vy_e is not None and not math.isfinite(float(vy_e)):
            vy_e = None
        if vx_n is None or vy_e is None:
            vx_n = vy_e = None
        self._update_tilt_bias(stamp, vx_n, vy_e, ek)
        if self._fdi_last_t is not None and stamp < self._fdi_last_t - 0.5:
            self._fdi_reset()
        dt = (stamp - self._fdi_last_t) if self._fdi_last_t is not None else 0.05
        self._fdi_last_t = stamp
        if dt <= 0.0 or dt > 1.0:
            dt = 0.05

        cd = self.drag_cd
        ekf_phys_err = None
        vio_phys_err = None
        ekf_phys_err_2s = None
        vio_phys_err_2s = None
        t_v_now = self.vio_vel_tmid if (vx_n is not None and self.vio_vel_tmid is not None) else stamp
        if vx_n is not None and len(self.vio_vel_hist) >= 2:
            v0_2 = None
            for e in self.vio_vel_hist:
                dt_h = t_v_now - e[0]
                if 1.45 <= dt_h <= 2.35:
                    if v0_2 is None or abs(dt_h - 2.0) < abs((t_v_now - v0_2[0]) - 2.0):
                        v0_2 = e
            if v0_2 is not None:
                dt_req2 = t_v_now - v0_2[0]
                res_v2 = self.ekf_tilt_dv(v0_2[0], t_v_now, min_span=0.80 * dt_req2)
                if res_v2 is not None:
                    dvx_t2, dvy_t2, _, _, _, _, span_v2 = res_v2
                    if span_v2 >= 0.80 * dt_req2:
                        vmx_v2 = 0.5 * (v0_2[1] + vx_n)
                        vmy_v2 = 0.5 * (v0_2[2] + vy_e)
                        vio_phys_err_2s = math.hypot((vx_n - v0_2[1]) - (dvx_t2 - cd * vmx_v2 * span_v2),
                                                     (vy_e - v0_2[2]) - (dvy_t2 - cd * vmy_v2 * span_v2))
                        self.last_vio_phys_err_2s = vio_phys_err_2s
        res2 = self.ekf_tilt_dv(stamp - 2.0, stamp, min_span=1.40)
        if res2 is not None:
            dvx_t2, dvy_t2, dvx_e2, dvy_e2, vmx_e2, vmy_e2, span2 = res2
            ekf_phys_err_2s = math.hypot(dvx_e2 - (dvx_t2 - cd * vmx_e2 * span2),
                                         dvy_e2 - (dvy_t2 - cd * vmy_e2 * span2))
            self.last_ekf_phys_err_2s = ekf_phys_err_2s

        r2d = self._compute_2d_residuals(stamp, vx_n, vy_e, ek, win_s=1.0)
        if r2d is None:
            r2d = self._compute_2d_residuals(stamp, vx_n, vy_e, ek, win_s=0.45)
        vc_alarm = False
        if r2d is not None:
            rex, rey, rvx, rvy, dvx_d, dvy_d, span = r2d
            ekf_phys_err = math.hypot(rex, rey)
            vio_phys_err = math.hypot(rvx, rvy)
            self.last_ekf_phys_err = ekf_phys_err
            self.last_vio_phys_err = vio_phys_err
            vc_alarm = self._step_vector_cusum(dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span)
            self._step_imm_3mode(dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span)
            if vc_alarm:
                already_susp = (stamp < self.ekf_vel_suspect_until)
                if not already_susp:
                    self.ekf_poison_events += 1
                self.ekf_vel_suspect_until = max(self.ekf_vel_suspect_until, stamp + 1.5)
                self._early_of_t = max(self._early_of_t, stamp)
                self._ekf_recover_since = None
        else:
            res = self.ekf_tilt_dv(stamp - 1.0, stamp)
            if res is not None:
                dvx_t, dvy_t, dvx_e, dvy_e, vmx_e, vmy_e, span = res
                ekf_phys_err = math.hypot(dvx_e - (dvx_t - cd * vmx_e * span),
                                          dvy_e - (dvy_t - cd * vmy_e * span))
                self.last_ekf_phys_err = ekf_phys_err
                if stamp < self.ekf_vel_suspect_until and ekf_phys_err > self.ekf_phys_err_thr:
                    self.ekf_vel_suspect_until = max(self.ekf_vel_suspect_until, stamp + self.ekf_suspect_hold_s)
                    self._ekf_recover_since = None

        # Sustained-poison latch renewal: once ekf_suspect is latched, keep it alive during steady-state
        # constant-velocity OF aliasing while VIO stays F=ma-consistent and EKF velocity remains diverged.
        if (stamp < self.ekf_vel_suspect_until and ek is not None
                and vx_n is not None and vy_e is not None
                and vio_phys_err is not None and vio_phys_err <= 0.25):
            if math.hypot(vx_n - ek[3], vy_e - ek[4]) >= 0.30:
                self.ekf_vel_suspect_until = max(self.ekf_vel_suspect_until, stamp + 1.5)
                self._ekf_recover_since = None

        # Early clear suspect latch ONLY once BOTH detector/velocity AND position correction
        # (|p_vio - p_ekf| <= 0.10 m, corr_m <= 0.08 m) have drained for 0.5 s (#119).
        if (not vc_alarm and stamp < self.ekf_vel_suspect_until and ek is not None and vx_n is not None
                and (ekf_phys_err is None or ekf_phys_err < 0.22)):
            pos_gap = (math.hypot(px - ek[0], py - ek[1])
                       if (px is not None and py is not None) else 0.0)
            corr_m = (float(self.last_out.get("corr_m", 0.0))
                      if (self.last_out is not None and math.isfinite(float(self.last_out.get("corr_m", 0.0))))
                      else 0.0)
            if math.hypot(vx_n - ek[3], vy_e - ek[4]) < 0.20 and pos_gap <= 0.10 and corr_m <= 0.08:
                if self._ekf_recover_since is None:
                    self._ekf_recover_since = stamp
                elif stamp - self._ekf_recover_since >= 0.5:
                    self.ekf_vel_suspect_until = -1e18
                    self._ekf_recover_since = None
            else:
                self._ekf_recover_since = None
        else:
            self._ekf_recover_since = None
        susp_now = (stamp < self.ekf_vel_suspect_until)
        if self._was_ekf_suspect and not susp_now:
            self.vio_xwin.clear()
            self._early_of_t = -1e18
        self._was_ekf_suspect = susp_now
        return susp_now, ekf_phys_err, vio_phys_err

    def vio_velocity(self, now):
        """Fallback body-FRD horizontal velocity from healthy OpenVINS when belly_vel is unavailable.
        Returns ([vf, vr, vd], [var_f, var_r, 100.0]) or None."""
        if not self.vio_vel_fallback or not self.allow_vio:
            return None
        vs = self.vio_state
        if vs is None or not vs["usable"] or vs["q"] < self.vio_q_recover:
            return None
        if self.ekf_pos is None or self.ekf_vel is None or self.ekf_yaw is None:
            return None
        if now - vs["stamp"] > 0.45 or self.vio_vel_ned is None:
            return None
        if len(self.vio_vel_buf) < 3 or (self.vio_vel_buf[-1][0] - self.vio_vel_buf[0][0]) < 0.12:
            return None
        if self.feats:
            fresh = [c for (t, c) in self.feats.values() if now - t < 1.0]
            if sum(fresh) < self.vio_feat_good:
                return None
        v_stamp, vx_n, vy_e = self.vio_vel_ned
        if now - v_stamp > 0.45 or self.vio_last_acc > 15.0:
            return None
        # Cancel OpenVINS + finite-diff midpoint lag (~150-400 ms in log26 / Mode 6) using pure attitude tilt F=ma
        # (uses only roll/pitch/yaw, NEVER EKF velocity, so stays 100% immune to EKF flow poisoning).
        t_mid = self.vio_vel_tmid if self.vio_vel_tmid is not None else v_stamp
        lag_s = now - t_mid
        if 0.04 <= lag_s <= 0.60:
            res_lag = self.ekf_tilt_dv(t_mid, now, min_span=0.04)
            if res_lag is not None:
                dvx_t, dvy_t, _, _, _, _, span_l = res_lag
                sc_l = min(1.2, lag_s / max(span_l, 1e-3))
                cd = self.drag_cd
                # Clamp +-1.80 m/s (covers up to ~4.5 m/s^2 sprints over 0.4 s without clipping 75% like +-0.35: #133)
                dvx_p = max(-1.80, min(1.80, (dvx_t - cd * (vx_n + 0.5 * dvx_t) * span_l) * sc_l))
                dvy_p = max(-1.80, min(1.80, (dvy_t - cd * (vy_e + 0.5 * dvy_t) * span_l) * sc_l))
                vx_n = vx_n + dvx_p
                vy_e = vy_e + dvy_p
        spd = math.hypot(vx_n, vy_e)
        if not math.isfinite(spd) or spd > self.vio_speed_max:
            return None
        qw, qx, qy, qz = quat_from_rpy_wxyz(self.ekf_roll, self.ekf_pitch, self.ekf_yaw)
        R_nb = mat_from_quat(qx, qy, qz, qw)
        vz_d = float(self.ekf_vel[2])
        vf = R_nb[0][0] * vx_n + R_nb[1][0] * vy_e + R_nb[2][0] * vz_d
        vr = R_nb[0][1] * vx_n + R_nb[1][1] * vy_e + R_nb[2][1] * vz_d
        ef = R_nb[0][0] * self.ekf_vel[0] + R_nb[1][0] * self.ekf_vel[1] + R_nb[2][0] * vz_d
        er = R_nb[0][1] * self.ekf_vel[0] + R_nb[1][1] * self.ekf_vel[1] + R_nb[2][1] * vz_d
        ed = R_nb[0][2] * self.ekf_vel[0] + R_nb[1][2] * self.ekf_vel[1] + R_nb[2][2] * vz_d
        if not (math.isfinite(vf) and math.isfinite(vr) and math.isfinite(ed)):
            return None
        sd = self.vio_vel_std + 0.12 * spd
        diff = math.hypot(vf - ef, vr - er)
        ekf_suspect = (now < self.ekf_vel_suspect_until)
        vio_phys_ok = (
            self.last_vio_phys_err is not None
            and (
                self.last_vio_phys_err <= 0.40
                or (
                    self.last_ekf_phys_err is not None
                    and self.last_ekf_phys_err >= 0.85
                    and self.last_vio_phys_err < 0.75 * self.last_ekf_phys_err
                    and self.last_ekf_phys_err >= self.last_vio_phys_err + 0.35
                )
            )
        )
        # F=ma-verified healthy VIO (real T810 lag-comp RMSE ~0.115 m/s) can be weighted tighter than
        # unverified default 0.25 m/s so 10 Hz EV_vel resists 50 Hz aliased optical flow from tick 0.
        if self.last_vio_phys_err is not None and self.last_vio_phys_err <= 0.12 and vs["q"] >= 80:
            sd = min(sd, 0.16 + 0.08 * spd)
        ep1 = self.last_ekf_phys_err
        vp1 = self.last_vio_phys_err
        ep2 = self.last_ekf_phys_err_2s
        vp2 = self.last_vio_phys_err_2s
        early_of_1s = (
            vp1 is not None and ep1 is not None
            and vp1 <= 0.08 and ep1 >= 0.10
            and ep1 >= 2.5 * vp1 and ep1 >= vp1 + 0.07
        )
        early_of_2s = (
            vp2 is not None and ep2 is not None
            and vp2 <= 0.10 and ep2 >= 0.15
            and ep2 >= 2.5 * vp2 and ep2 >= vp2 + 0.10
        )
        early_of_guard = (
            self.ekf_phys_err_thr > 0.0
            and (early_of_1s or early_of_2s)
            and diff >= 0.09
        )
        if early_of_guard:
            # Stamp in VIO timestamp domain (vs["stamp"]) so stamp - _early_of_t is never negative from vio_age
            self._early_of_t = max(self._early_of_t, vs["stamp"])
        early_of_hold = (
            -0.25 <= (vs["stamp"] - self._early_of_t) <= 1.2
            and vio_phys_ok
            and diff >= 0.05
        )
        max_lead = self.vio_vel_max_lead
        if (ekf_suspect and vio_phys_ok) or early_of_guard or early_of_hold:
            # Outvote 50 Hz aliased optical flow while keeping sent innovation (<= max_lead) inside EKF2_EVV_GATE=3.0
            eff_diff = min(diff, max_lead)
            sd = min(sd, max(0.09 + 0.04 * spd, 0.36 * eff_diff))
        # Fail-safe right after a drift re-anchor (last_vio_phys_err is None): never send large
        # unverified disagreement velocity before F=ma consistency has warmed up (log80 t=136.78 s).
        if self.ekf_phys_err_thr > 0.0 and self.last_vio_phys_err is None and diff > 0.30:
            return None
        if diff > max_lead:
            # Fail-safe: require finite verified vio_phys_err <= 0.40 (never treat None as OK after drift re-anchor)
            if ekf_suspect and vio_phys_ok:
                # Clamp velocity lead inside PX4 EKF2_EVV_GATE so EKF pulls back smoothly without a reset kick
                sc = max_lead / diff
                vf = ef + (vf - ef) * sc
                vr = er + (vr - er) * sc
            else:
                return None
        self.vio_vel_sent += 1
        return ([vf, vr, ed], [sd * sd, sd * sd, 100.0])

    def filter_belly_vel(self, now, bv, skip_fusion_cal=False):
        """Guard belly EV_vel against non-finite values and unphysical single-tick spikes.
        Yaw-turn blink holdover (<= 0.35 s, white-floor/disagree/height/flag gated) lives strictly in
        BellyVel.velocity() so there is never double-hold chaining or safety-gate bypass (MC-BUG-2, RT-01/02)."""
        if bv is None or not math.isfinite(float(now)):
            return None
        try:
            vel, var = bv
            vf, vr, ed = float(vel[0]), float(vel[1]), float(vel[2])
            var_f, var_r, var_d = float(var[0]), float(var[1]), float(var[2])
        except (TypeError, ValueError, IndexError):
            return None
        if not (math.isfinite(vf) and math.isfinite(vr) and math.isfinite(ed)
                and math.isfinite(var_f) and math.isfinite(var_r) and math.isfinite(var_d)
                and var_f > 0.0 and var_r > 0.0 and var_d > 0.0):
            return None
        # Reject impossible single-tick flow spike (> 1.1 m/s step in <= 0.18 s at low tilt).
        # Only apply yaw de-rotation when BOTH previous and current ekf_yaw are initialized (RT-02c).
        if self._last_belly_vel is not None:
            lt, lvf, lvr, _led, _lsf, _lsr, lyaw = self._last_belly_vel
            dt_b = now - lt
            if (0.0 < dt_b <= 0.18 and self.ekf_tilt_deg < 15.0
                    and self.ekf_yaw is not None and lyaw is not None):
                dy = wrap_pi(self.ekf_yaw - lyaw)
                cd, sd_y = math.cos(dy), math.sin(dy)
                pf = cd * lvf + sd_y * lvr
                pr = -sd_y * lvf + cd * lvr
                if math.hypot(vf - pf, vr - pr) > max(1.1, 6.0 * dt_b):
                    return None
        self._reckon(now, vf, vr)
        self._last_belly_vel = (now, vf, vr, ed, math.sqrt(var_f), math.sqrt(var_r), self.ekf_yaw)
        if self.ekf_yaw is not None and math.isfinite(self.ekf_yaw):
            qw, qx, qy, qz = quat_from_rpy_wxyz(self.ekf_roll, self.ekf_pitch, self.ekf_yaw)
            R_nb = mat_from_quat(qx, qy, qz, qw)
            vn = R_nb[0][0] * vf + R_nb[0][1] * vr + R_nb[0][2] * ed
            ve = R_nb[1][0] * vf + R_nb[1][1] * vr + R_nb[1][2] * ed
            if math.isfinite(vn) and math.isfinite(ve):
                self._last_belly_ned = (now, vn, ve)
                self.on_belly_drift(now)
            if self.ekf_vel is not None and self.ekf_yaw is not None and now >= self.ekf_vel_suspect_until:
                # Exact 3D R_nb.T @ ekf_vel (matches belly_vel.py body-FRD projection under pitch/roll)
                ev0, ev1, ev2 = self.ekf_vel[0], self.ekf_vel[1], self.ekf_vel[2]
                ef_b = R_nb[0][0] * ev0 + R_nb[1][0] * ev1 + R_nb[2][0] * ev2
                er_b = R_nb[0][1] * ev0 + R_nb[1][1] * ev1 + R_nb[2][1] * ev2
                in_outage = (
                    self.active_source in ("lidar_odom", "holdover")
                    or (self.active_source == "none" and self._odom_ever_anchored)
                )
                if in_outage:
                    self.fusion_ekf.on_belly_vel(
                        now, (vf, vr), (ef_b, er_b), self.ekf_yaw, 90, outage=True,
                    )
                elif not skip_fusion_cal and not self.land_hold:
                    self.fusion_ekf.on_belly_vel(
                        now, (vf, vr), (ef_b, er_b), self.ekf_yaw, 90, outage=False,
                    )
        return ([vf, vr, ed], [var_f, var_r, var_d])

    def _vio_quality(self, speed_xy, acc_xy, cov, stamp, now, ext_quality):
        if speed_xy > self.vio_speed_max:
            return -1, "speed %.1f" % speed_xy
        if acc_xy > self.vio_acc_max:
            return -1, "acc %.0f" % acc_xy
        if ext_quality is not None:
            q, why = int(ext_quality), ""
            if q < 50:
                why = "ext_q %d" % q
        else:
            q, why = 100, ""
            if self.feats:
                fresh = [c for (t, c) in self.feats.values() if now - t < 1.0]
                n = sum(fresh)
                if n <= self.vio_feat_min:
                    q = 1
                elif n < self.vio_feat_good:
                    q = int(100.0 * (n - self.vio_feat_min) / max(self.vio_feat_good - self.vio_feat_min, 1))
                if q < 50:
                    why = "feat %d" % n
            if cov is not None and len(cov) == 36:
                try:
                    c0, c7, c14 = float(cov[0]), float(cov[7]), float(cov[14])
                    cov_fin = math.isfinite(c0) and math.isfinite(c7) and math.isfinite(c14)
                except (TypeError, ValueError):
                    cov_fin = False
                if not cov_fin:
                    if q > 30:
                        q, why = 30, "cov_nan"
                else:
                    sig = math.sqrt(max(c0, c7, c14, 0.0))
                    if self.vio_sigma_rate > 0.0:
                        self.vio_sig_hist.append((stamp, sig))
                        while len(self.vio_sig_hist) > 2 and stamp - self.vio_sig_hist[0][0] > 2.0:
                            self.vio_sig_hist.pop(0)
                        dt_s = stamp - self.vio_sig_hist[0][0]
                        if dt_s > 0.5:
                            rate = (sig - self.vio_sig_hist[0][1]) / dt_s
                            if rate > self.vio_sigma_rate and q > 30:
                                q, why = 30, "dsig %.2f" % rate
                    elif sig > 0.30 and q > 30:
                        q, why = 30, "sig %.2f" % sig
            if self.vio_t_session is not None and stamp - self.vio_t_session < self.vio_settle_s and q > 40:
                q, why = 40, "settle"

        if stamp < self.vio_yramp_until:
            self.vio_t_q_ok = None
            q = min(q, 49)
            if not why:
                why = self.vio_yramp_reason

        # Hysteresis across 50
        if self.vio_q_hold > 0.0:
            if not self.vio_q_low:
                if q < 50:
                    self.vio_q_low = True
                    self.vio_t_q_ok = None
                    self.vio_need_reanchor = True
            else:
                if q >= self.vio_q_recover:
                    if self.vio_t_q_ok is None:
                        self.vio_t_q_ok = stamp
                    if stamp - self.vio_t_q_ok >= self.vio_q_hold:
                        self.vio_q_low = False
                        self.vio_t_q_ok = None
                    else:
                        q = min(q, 49)
                        if not why:
                            why = "hyst"
                else:
                    self.vio_t_q_ok = None
                    q = min(q, 49)
                    if not why:
                        why = "hyst"
        return q, why

    def on_vio_pose(self, stamp, p, q_xyzw, cov, now, prealigned_ned=False, ext_quality=None):
        """Process an OpenVINS pose (or prealigned NED VIO pose in offline ULog replay)."""
        if not self.allow_vio:
            return
        if not (math.isfinite(float(stamp)) and math.isfinite(float(now))):
            return
        try:
            pf = (float(p[0]), float(p[1]), float(p[2]))
            qf = (float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3]))
        except (TypeError, ValueError, IndexError):
            return
        if not (all(math.isfinite(v) for v in pf) and all(math.isfinite(v) for v in qf)):
            return
        if (qf[0] * qf[0] + qf[1] * qf[1] + qf[2] * qf[2] + qf[3] * qf[3]) < 1e-12:
            return
        # Ignore duplicate VIO timestamp without resetting the entire session (avoids 1.3 s blackout)
        if self.vio_last_stamp is not None and abs(stamp - self.vio_last_stamp) <= 1e-6:
            return
        if prealigned_ned:
            p_L = [pf[0], pf[1], pf[2]]
            R_BL = mat_from_quat(*qf)
        else:
            p_L, R_BL = ov_to_frd(pf, qf)

        ek = self.ekf_at(stamp)
        ekf_spd = math.hypot(ek[3], ek[4]) if ek is not None else 0.0
        yaw_L = yaw_of(R_BL)
        gy_now = self.gyro_yaw_at(stamp)
        pred_yaw = self._gyro_pred_yaw(stamp)

        gap = (self.vio_last_stamp is None or stamp <= self.vio_last_stamp
               or stamp - self.vio_last_stamp > self.vio_gap_s)
        dt = (stamp - self.vio_last_stamp) if (not gap and self.vio_last_stamp is not None) else 0.0

        if gap:
            self.vio_sessions += 1
            self.vio_R_al = None
            self.vio_off = None
            self.vio_prev_pL = None
            self.vio_prev_yaw_L = None
            self.vio_prev_vel = None
            self.vio_sig_hist = []
            self.vio_xwin.clear()
            self.vio_ywin.clear()
            self.vio_yalign_times.clear()
            self.vio_vel_buf.clear()
            self.vio_vel_hist.clear()
            self.vio_vel_ned = None
            self.vio_vel_tmid = None
            self.last_vio_phys_err = None
            self.vio_last_acc = 0.0
            self._fdi_reset()
            self.vio_yramp_until = -1e18
            self.vio_t_session = stamp
            self.vio_q_low = True
            self.vio_t_q_ok = None
            self.vio_reanchor_pending = False
            self.vio_need_reanchor = True

        # Compute raw step & speed before re-anchoring
        speed_xy = 0.0
        acc_xy = 0.0
        jump = False
        jump_why = ""
        ekf_suspect_now = (stamp < self.ekf_vel_suspect_until)
        prev_vio_spd = math.hypot(self.vio_prev_vel[0], self.vio_prev_vel[1]) if self.vio_prev_vel is not None else ekf_spd
        if not gap and self.vio_prev_pL is not None and dt > 1e-4:
            dx = p_L[0] - self.vio_prev_pL[0]
            dy = p_L[1] - self.vio_prev_pL[1]
            dxy = math.hypot(dx, dy)
            speed_xy = dxy / dt
            ek_prev = self.ekf_at(self.vio_last_stamp) if self.vio_R_al is not None else None
            if self.vio_R_al is not None:
                v_ned = matvec(self.vio_R_al, [dx / dt, dy / dt, 0.0])
                if self.vio_prev_vel is not None:
                    acc_xy = math.hypot(v_ned[0] - self.vio_prev_vel[0], v_ned[1] - self.vio_prev_vel[1]) / dt
                self.vio_prev_vel = v_ned
                # Compare step against EKF motion over same dt (skip when EKF velocity is suspect or EKF just XY-reset)
                no_step_xy_rst = (self.last_xy_rst_t is None or self.last_xy_rst_t <= self.vio_last_stamp)
                if ek is not None and ek_prev is not None and not ekf_suspect_now and no_step_xy_rst:
                    d_ned = matvec(self.vio_R_al, [dx, dy, 0.0])
                    step_err = math.hypot(d_ned[0] - (ek[0] - ek_prev[0]), d_ned[1] - (ek[1] - ek_prev[1]))
                    if step_err > max(self.vio_jump_m, 1.5 * dt):
                        jump = True
                        jump_why = "step %.2f" % step_err
            spd_ref = max(ekf_spd, prev_vio_spd) if ekf_suspect_now else ekf_spd
            if dxy > max(self.vio_jump_m, (spd_ref + 1.5) * dt):
                jump = True
                jump_why = jump_why or ("jump %.2f" % dxy)
            if self.vio_prev_yaw_L is not None:
                dyaw_L = wrap_pi(yaw_L - self.vio_prev_yaw_L)
                gy_prev = self.gyro_yaw_at(self.vio_last_stamp) if self.vio_last_stamp is not None else None
                if gy_now is not None and gy_prev is not None:
                    yaw_step_err = abs(wrap_pi(dyaw_L - (gy_now - gy_prev)))
                elif ek is not None and ek_prev is not None:
                    yaw_step_err = abs(wrap_pi(dyaw_L - wrap_pi(ek[8] - ek_prev[8])))
                else:
                    yaw_step_err = abs(dyaw_L)
                if yaw_step_err > max(math.radians(self.vio_yaw_jump_deg), math.radians(60.0) * dt):
                    jump = True
                    jump_why = jump_why or ("yjump %.1f" % math.degrees(yaw_step_err))

        self.vio_last_stamp = stamp
        self.vio_prev_pL = list(p_L)
        self.vio_prev_yaw_L = yaw_L

        # Defer alignment if features are dead on a fresh session (unless external quality)
        if self.vio_R_al is None:
            if ext_quality is None and self.feats:
                fresh = [c for (t, c) in self.feats.values() if now - t < 1.0]
                if sum(fresh) < self.vio_feat_min:
                    self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                                      "q": 1, "why": "defer", "usable": False}
                    return
            if not self._align_vio(p_L, R_BL, stamp, now, target_yaw=pred_yaw):
                return
            self.vio_reanchor_pending = False

        if jump:
            # Re-anchor immediately to current EKF pose; require 1 clean follow-up frame
            self._align_vio(p_L, R_BL, stamp, now, target_yaw=pred_yaw)
            self.vio_prev_vel = None
            self.vio_reanchor_pending = True
            self.vio_reanchors += 1
            if self.active_source == "vio":
                self.reanchors += 1
            self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                              "q": 0, "why": jump_why, "usable": False}
            return

        q, why = self._vio_quality(speed_xy, acc_xy, cov, stamp, now, ext_quality)
        if q < 0:
            self._align_vio(p_L, R_BL, stamp, now, target_yaw=pred_yaw)
            self.vio_prev_vel = None
            self.vio_reanchor_pending = True
            self.vio_q_low = True
            self.vio_t_q_ok = None
            self.vio_need_reanchor = True
            self.vio_reanchors += 1
            if self.active_source == "vio":
                self.reanchors += 1
            self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                              "q": 0, "why": why, "usable": False}
            return

        # Re-anchor when recovering from low quality so bad-stretch drift is never injected
        if q >= 50 and self.vio_need_reanchor:
            self._align_vio(p_L, R_BL, stamp, now, target_yaw=pred_yaw)
            self.vio_need_reanchor = False
            self.vio_reanchors += 1
            if self.active_source == "vio":
                self.reanchors += 1

        R = matmul(self.vio_R_al, R_BL)
        rp = matvec(self.vio_R_al, p_L)
        px, py = rp[0] + self.vio_off[0], rp[1] + self.vio_off[1]
        pyaw = yaw_of(R)
        self.vio_last_acc = acc_xy

        # Track smoothed OpenVINS NED velocity & evaluate EKF F=ma tilt-physics consistency
        vio_vel = None
        if q >= 50:
            if not self.vio_vel_buf or stamp - self.vio_vel_buf[-1][0] >= 0.03:
                self.vio_vel_buf.append((stamp, p_L[0], p_L[1]))
            vio_vel = self._vio_vel_from_buf(stamp, p_L)
            if vio_vel is not None:
                self.vio_vel_ned = (stamp, vio_vel[0], vio_vel[1])
                t_hist = self.vio_vel_tmid if self.vio_vel_tmid is not None else stamp
                if not self.vio_vel_hist or t_hist - self.vio_vel_hist[-1][0] >= 0.04:
                    self.vio_vel_hist.append((t_hist, vio_vel[0], vio_vel[1]))
        else:
            self.vio_vel_buf.clear()
            self.vio_vel_hist.clear()
            self.vio_vel_ned = None
            self.vio_vel_tmid = None
            self.last_vio_phys_err = None

        ekf_suspect, ekf_phys_err, vio_phys_err = self._check_ekf_poison(
            stamp, vio_vel[0] if vio_vel is not None else None,
            vio_vel[1] if vio_vel is not None else None, ek, px=px, py=py,
        )

        # Sliding-window VIO vs EKF/gyro consistency check (catches smooth runaway XY/yaw drift)
        if ek is not None and q >= 50:
            if not self.vio_xwin or stamp - self.vio_xwin[-1][0] >= 0.04:
                self.vio_xwin.append((stamp, px, py, ek[0], ek[1]))
            if not self.vio_ywin or stamp - self.vio_ywin[-1][0] >= 0.04:
                self.vio_ywin.append((stamp, pyaw, ek[8], gy_now))
            while len(self.vio_xwin) > 2 and stamp - self.vio_xwin[0][0] > 6.0:
                self.vio_xwin.popleft()
            while len(self.vio_ywin) > 2 and stamp - self.vio_ywin[0][0] > 3.0:
                self.vio_ywin.popleft()
            if len(self.vio_xwin) >= 2:
                w0_xy = next((e for e in self.vio_xwin if stamp - e[0] <= 1.0), self.vio_xwin[-1])
                err_vec = 0.0
                ekf_mag = 0.0
                if stamp - w0_xy[0] >= 0.4:
                    dvx, dvy = px - w0_xy[1], py - w0_xy[2]
                    dex, dey = ek[0] - w0_xy[3], ek[1] - w0_xy[4]
                    err_vec = math.hypot(dvx - dex, dvy - dey)
                    ekf_mag = math.hypot(dex, dey)
                w0_3 = self.vio_xwin[0]
                err_3 = 0.0
                ekf_mag_3 = 0.0
                if stamp - w0_3[0] >= 2.0:
                    err_3 = math.hypot((px - w0_3[1]) - (ek[0] - w0_3[3]), (py - w0_3[2]) - (ek[1] - w0_3[4]))
                    ekf_mag_3 = math.hypot(ek[0] - w0_3[3], ek[1] - w0_3[4])
                thr_1 = min(self.vio_ekf_err_m, 0.25) if ekf_mag < 0.25 else max(self.vio_ekf_err_m, 0.45 * ekf_mag)
                thr_3 = min(self.vio_ekf_err_m, 0.22) if ekf_mag_3 < 0.25 else max(self.vio_ekf_err_m, 0.38 * ekf_mag_3)
                if err_vec > thr_1 or err_3 > thr_3:
                    # F=ma arbiter (log25): do not re-anchor healthy VIO onto a flow-poisoned EKF!
                    feats_ok = True
                    if self.feats:
                        fresh = [c for (t, c) in self.feats.values() if now - t < 1.0]
                        feats_ok = (sum(fresh) >= self.vio_feat_good)
                    ep2_w = self.last_ekf_phys_err_2s
                    vp2_w = self.last_vio_phys_err_2s
                    rel_ekf_worse = (
                        self.ekf_phys_err_thr > 0.0
                        and ekf_phys_err is not None and vio_phys_err is not None
                        and (
                            (ekf_phys_err > min(0.24, self.ekf_phys_err_thr)
                             and vio_phys_err <= 0.22 and ekf_phys_err >= vio_phys_err + 0.15)
                            or (-0.25 <= (stamp - self._early_of_t) <= 3.0
                                and vio_phys_err <= 0.40 and ekf_phys_err >= vio_phys_err)
                            or (ekf_phys_err >= 0.85 and vio_phys_err < 0.75 * ekf_phys_err
                                and ekf_phys_err >= vio_phys_err + 0.35)
                        )
                    )
                    if rel_ekf_worse:
                        if stamp >= self.ekf_vel_suspect_until:
                            self.ekf_poison_events += 1
                        self.ekf_vel_suspect_until = max(self.ekf_vel_suspect_until, stamp + self.ekf_suspect_hold_s)
                        self._ekf_recover_since = None
                        self._was_ekf_suspect = True
                        ekf_suspect = True
                    # Avoid recovery deadlock (log25): while ekf_suspect is active and vio_vel_hist is still
                    # warming up (~0.40-0.55 s after a re-anchor), wait until vio_phys_err is computed before
                    # blaming VIO (unless displacement error is catastrophic > 1.5 m).
                    vio_warmup_grace = (
                        ekf_suspect and feats_ok and (not self.vio_q_low) and q >= self.vio_q_recover
                        and vio_phys_err is None and (stamp - w0_xy[0]) < 0.65 and max(err_vec, err_3) < 1.5
                    )
                    vio_phys_good = (
                        vio_phys_err is not None
                        and (vio_phys_err <= 0.40
                             or (ekf_phys_err is not None and ekf_phys_err >= 0.85
                                 and vio_phys_err < 0.75 * ekf_phys_err
                                 and ekf_phys_err >= vio_phys_err + 0.35))
                    )
                    vio_phys_ok = (
                        vio_warmup_grace
                        or (ekf_suspect and feats_ok and (not self.vio_q_low) and q >= self.vio_q_recover
                            and vio_vel is not None and vio_phys_good)
                    )
                    if vio_phys_ok:
                        if not why:
                            why = "ekf_pois %.2f" % max(err_vec, err_3)
                    else:
                        self._align_vio(p_L, R_BL, stamp, now, target_yaw=pred_yaw)
                        self.vio_prev_vel = None
                        self.vio_reanchor_pending = True
                        self.vio_q_low = True
                        self.vio_t_q_ok = None
                        self.vio_need_reanchor = True
                        self.vio_reanchors += 1
                        if self.active_source == "vio":
                            self.reanchors += 1
                        self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                                          "q": 0, "why": "drift %.2f" % max(err_vec, err_3), "usable": False}
                        return
            if len(self.vio_ywin) >= 2:
                w0_y = self.vio_ywin[0]
                dt_y = stamp - w0_y[0]
                if dt_y >= 0.4:
                    dvyaw = wrap_pi(pyaw - w0_y[1])
                    yramp_hit = False
                    if gy_now is not None and w0_y[3] is not None:
                        dgyaw = gy_now - w0_y[3]
                        yaw_err = abs(wrap_pi(dvyaw - dgyaw))
                        yaw_thr = max(math.radians(self.vio_gyro_yaw_err_deg), 0.15 * abs(dgyaw))
                        yramp_hit = (dt_y >= 0.8 and yaw_err > math.radians(1.2)
                                     and yaw_err > max(math.radians(1.3) * dt_y, 0.15 * abs(dgyaw)))
                    else:
                        deyaw = wrap_pi(ek[8] - w0_y[2])
                        yaw_err = abs(wrap_pi(dvyaw - deyaw))
                        yaw_thr = max(math.radians(self.vio_ekf_yaw_err_deg), 0.35 * abs(deyaw))
                    cum_err = abs(wrap_pi(pyaw - pred_yaw)) if pred_yaw is not None else 0.0
                    while self.vio_yalign_times and stamp - self.vio_yalign_times[0] > 4.0:
                        self.vio_yalign_times.popleft()
                    if yaw_err > yaw_thr or cum_err > math.radians(1.8) or yramp_hit:
                        # If gyro agrees VIO has no yaw rate ramp (only cumulative lidar/EKF offset),
                        # silently re-align VIO when lidar is primary (keeping VIO hot as backup) or
                        # up to twice per 4 s within 4 deg when VIO is primary.
                        gentle_ok = (
                            not yramp_hit and yaw_err <= yaw_thr
                            and not self.vio_q_low and q >= 50 and self.vio_off is not None
                            and (self.active_source in ("lidar", "lidar_r2")
                                 or (cum_err <= math.radians(4.0) and len(self.vio_yalign_times) < 2))
                        )
                        if gentle_ok:
                            self._align_vio(p_L, R_BL, stamp, now, target_xy=(px, py),
                                            target_yaw=pred_yaw, clear_xwin=False)
                            if self.active_source not in ("lidar", "lidar_r2"):
                                self.vio_yalign_times.append(stamp)
                            self.vio_reanchors += 1
                            R = matmul(self.vio_R_al, R_BL)
                            rp = matvec(self.vio_R_al, p_L)
                            px, py = rp[0] + self.vio_off[0], rp[1] + self.vio_off[1]
                            pyaw = yaw_of(R)
                            if not why:
                                why = "yalign %.1f" % math.degrees(max(yaw_err, cum_err))
                        else:
                            self._align_vio(p_L, R_BL, stamp, now, target_yaw=pred_yaw)
                            self.vio_prev_vel = None
                            self.vio_reanchor_pending = True
                            self.vio_q_low = True
                            self.vio_t_q_ok = None
                            self.vio_need_reanchor = True
                            self.vio_yramp_until = stamp + 1.5
                            self.vio_yramp_reason = "yramp" if yramp_hit else "ydrift"
                            self.vio_reanchors += 1
                            if self.active_source == "vio":
                                self.reanchors += 1
                            why_y = ("%s %.1f" % (self.vio_yramp_reason, math.degrees(max(yaw_err, cum_err))))
                            self.vio_state = {"stamp": stamp, "t_rx": now, "x": NAN, "y": NAN, "yaw": NAN,
                                              "q": 0, "why": why_y, "usable": False}
                            return

        usable = (q >= 50)
        if usable and self.vio_reanchor_pending:
            # First clean frame after a jump confirms smoothness; accept now at anchored pose
            self.vio_reanchor_pending = False

        self.vio_state = {
            "stamp": stamp, "t_rx": now, "x": px, "y": py, "yaw": pyaw,
            "q": q, "why": why, "usable": usable,
            "p_L": list(p_L), "R_BL": R_BL,
        }
        if usable and self.vio_R_al is not None:
            self.fusion_ekf.on_vio(
                stamp, (p_L[0], p_L[1]), yaw_of(R_BL), q,
                rotation=self.vio_R_al,
                session=(self.vio_sessions, self._vio_align_epoch),
            )
        else:
            self.fusion_ekf._prev_vio = None

    # ---- Periodic supervisor step ----

    def _vio_prop_delta(self, stamp, now):
        """Propagate a VIO pose measured at `stamp` forward to `now` via EKF delta (matching lidar)."""
        dt_prop = max(0.0, min(now - stamp, self.stale_s))
        ek_s = self.ekf_at(stamp)
        no_xy_rst = (self.last_xy_rst_t is None or self.last_xy_rst_t <= stamp)
        if ek_s is not None and no_xy_rst:
            d_ex = self.ekf_pos[0] - ek_s[0]
            d_ey = self.ekf_pos[1] - ek_s[1]
            if math.hypot(d_ex, d_ey) <= 0.50:
                dx, dy = d_ex, d_ey
            else:
                dx, dy = ek_s[3] * dt_prop, ek_s[4] * dt_prop
        else:
            vx_p = ek_s[3] if ek_s is not None else self.ekf_vel[0]
            vy_p = ek_s[4] if ek_s is not None else self.ekf_vel[1]
            dx, dy = vx_p * dt_prop, vy_p * dt_prop
        gy_now = self.gyro_yaw_at(now)
        gy_s = self.gyro_yaw_at(stamp)
        if gy_now is not None and gy_s is not None:
            dyaw = wrap_pi(gy_now - gy_s)
        else:
            ey_s = ek_s[8] if ek_s is not None else self.ekf_yaw
            dyaw = wrap_pi(self.ekf_yaw - ey_s)
        return dx, dy, dyaw

    def _log_none(self, now):
        if self.log is None:
            return
        if self._last_none_log_t is not None and now - self._last_none_log_t < 0.9 / self.rate_hz:
            return
        self._last_none_log_t = now
        ex = self.ekf_pos[0] if self.ekf_pos is not None else NAN
        ey = self.ekf_pos[1] if self.ekf_pos is not None else NAN
        eyaw = self.ekf_yaw if self.ekf_yaw is not None else NAN
        corr_m = math.hypot(self.corr_xy[0], self.corr_xy[1])
        vq = self.vio_state["q"] if self.vio_state is not None else -1
        vw = self.vio_state["why"] if self.vio_state is not None else ""
        lr = self.lidar_fix["rank"] if self.lidar_fix is not None else -1
        li = self.lidar_fix["inl"] if self.lidar_fix is not None else 0.0
        self.log.write(
            "%.3f,%.3f,none,0,%.4f,%.4f,%.4f,nan,nan,nan,nan,nan,nan,nan,nan,%.4f,nan,%d,%.2f,%d,%s,%d\n"
            % (now, now, ex, ey, eyaw, corr_m, lr, li, vq, vw, self.reanchors)
        )

    def step(self, now, vel_aiding_ok=False):
        """Run one publish tick at time `now` (s). Returns dict to publish or None."""
        try:
            now = float(now)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(now):
            return None
        if (not self.ekf_xy_valid or self.ekf_pos is None or self.ekf_lpos_t is None
                or self.ekf_yaw is None or self.ekf_att_t is None):
            self.active_source = "none"
            self._r2_using_vio = False
            self.hover_hold = False
            self.hover_since = None
            self._prev_hover_calm = False
            self._prev_yaw_inplace = False
            self._log_none(now)
            return None
        if now - self.ekf_lpos_t > self.stale_s or now - self.ekf_att_t > self.stale_s:
            self.active_source = "none"
            self._r2_using_vio = False
            self.hover_hold = False
            self.hover_since = None
            self._prev_hover_calm = False
            self._prev_yaw_inplace = False
            self._log_none(now)
            return None

        # 1. Pick highest-priority fresh source: lidar (rank-3) > lidar_r2 (corridor) > VIO > holdover > none
        cand_source = "none"
        ref_xy = None
        ref_yaw = None
        t_sample = None
        p_ekf_xy = None
        ekf_yaw_ref = None
        vio_prop = (0.0, 0.0, 0.0)
        vio_age = None

        vs = self.vio_state
        vio_fresh = (
            self.allow_vio
            and vs is not None
            and vs["usable"]
            and math.isfinite(vs["x"])
            and math.isfinite(vs["y"])
            and math.isfinite(vs["yaw"])
            and -0.10 <= now - vs["stamp"] <= self.stale_s
        )
        vio_r2_fresh = vio_fresh

        lf = self.lidar_fix
        lidar_age = (now - lf["t"]) if lf is not None else 1e9
        max_carry_s = self.lidar_stale_s + self.lidar_drop_grace_s
        lidar_in_grace = (
            self.active_source == "lidar"
            and self.lidar_drop_grace_s > 0.0
            and lf is not None
            and lf["rank"] == 3
            and self.lidar_stale_s < lidar_age <= max_carry_s
        )
        r2_min_pts = min(self.lidar_min_pts, 16)
        r2_aid_ok = (
            lf is not None
            and lf["rank"] == 2
            and lf.get("u_ned") is not None
            and lf.get("r2_aid", False)
            and lf["inl"] >= max(self.lidar_min_inl, 0.55)
            and lf["n"] >= r2_min_pts
            and -0.10 <= lidar_age <= self.lidar_stale_s
        )
        r2_locked_ok = (
            not self.lidar_lost
            and lf is not None
            and lf["rank"] == 2
            and lf.get("u_ned") is not None
            and lf["inl"] >= max(self.lidar_min_inl, 0.55)
            and lf["n"] >= r2_min_pts
            and -0.10 <= lidar_age <= self.lidar_stale_s
        )
        r3_locked_ok = (
            not self.lidar_lost
            and lf is not None
            and lf["rank"] == 3
            and lf["inl"] >= self.lidar_min_inl
            and (lf["n"] >= self.lidar_min_pts or lf.get("sparse_r3", False))
            and ((-0.10 <= lidar_age <= self.lidar_stale_s) or lidar_in_grace)
        )
        lidar_fresh = bool(self.allow_lidar and (r3_locked_ok or r2_locked_ok or r2_aid_ok))
        if lidar_fresh:
            dt_prop = max(0.0, min(lidar_age, max_carry_s))
            d_ex = self.ekf_pos[0] - lf["ekf_x"]
            d_ey = self.ekf_pos[1] - lf["ekf_y"]
            # Scale EKF-delta carry cap with lidar_age (up to 2.5 m/s + 0.3 m) so 1.0 m/s cruise never
            # snaps backward across 0.8 m during a 0.9-1.2 s lidar gap inside lidar_stale_s.
            max_d_ekf = max(0.8, 2.5 * dt_prop + 0.3)
            no_xy_rst = (
                (self.last_xy_rst_t is None or self.last_xy_rst_t <= lf["t"])
                and self.ekf_rst_counts["xy"] == lf.get("xy_rst", self.ekf_rst_counts["xy"])
            )
            if lidar_in_grace and not (no_xy_rst and math.hypot(d_ex, d_ey) <= max_d_ekf):
                lidar_fresh = False
                lidar_in_grace = False
        if lidar_fresh:
            if no_xy_rst and math.hypot(d_ex, d_ey) <= max_d_ekf and lidar_age <= max_carry_s:
                lx_p = lf["x"] + d_ex
                ly_p = lf["y"] + d_ey
            else:
                lx_p = lf["x"] + lf["ekf_vx"] * dt_prop
                ly_p = lf["y"] + lf["ekf_vy"] * dt_prop
            p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
            gy_now = self.gyro_yaw_at(now)
            gy_att = self.gyro_yaw_at(self.ekf_att_t) if self.ekf_att_t is not None else None
            if gy_now is not None and gy_att is not None:
                ekf_yaw_ref = wrap_pi(self.ekf_yaw + (gy_now - gy_att))
            else:
                ekf_yaw_ref = self.ekf_yaw
            if gy_now is not None and lf.get("gyaw") is not None:
                ref_yaw = wrap_pi(lf["yaw"] + (gy_now - lf["gyaw"]))
            else:
                ref_yaw = wrap_pi(lf["yaw"] + wrap_pi(ekf_yaw_ref - lf["ekf_yaw"]))
            if gy_now is not None:
                self.yaw_anchor = (now, ref_yaw, gy_now)
            t_sample = now
            if lf["rank"] == 3:
                ref_xy = [lx_p, ly_p]
                cand_source = "lidar"
            else:
                # Rank-2 corridor: constrain cross-track along u_ned, anchor along-corridor to fresh VIO else EKF
                unx, uny = lf["u_ned"]
                self._last_r2_uned = [unx, uny]
                if vio_r2_fresh:
                    vio_prop = self._vio_prop_delta(vs["stamp"], now)
                    vio_age = max(0.0, now - vs["stamp"])
                    base_xy = [vs["x"] + vio_prop[0], vs["y"] + vio_prop[1]]
                else:
                    base_xy = list(p_ekf_xy)
                cross = unx * (lx_p - base_xy[0]) + uny * (ly_p - base_xy[1])
                ref_xy = [base_xy[0] + unx * cross, base_xy[1] + uny * cross]
                cand_source = "lidar_r2"
        elif vio_fresh:
            # Propagate VIO from vs["stamp"] -> now via EKF delta so timestamp_sample stays uniform
            # with lidar/holdover (~0 ms lag to PX4 << EKF2_DELAY_MAX 200 ms, eliminating the >400 ms
            # timestamp_sample jumps across vio<->holdover transitions that triggered 20 xy resets in log86).
            vio_prop = self._vio_prop_delta(vs["stamp"], now)
            vio_age = max(0.0, now - vs["stamp"])
            ref_xy = [vs["x"] + vio_prop[0], vs["y"] + vio_prop[1]]
            ref_yaw = wrap_pi(vs["yaw"] + vio_prop[2])
            p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
            gy_now = self.gyro_yaw_at(now)
            gy_att = self.gyro_yaw_at(self.ekf_att_t) if self.ekf_att_t is not None else None
            if gy_now is not None and gy_att is not None:
                ekf_yaw_ref = wrap_pi(self.ekf_yaw + (gy_now - gy_att))
            else:
                ekf_yaw_ref = self.ekf_yaw
            min_step = min(0.05, 0.5 / max(self.rate_hz, 1.0))
            t_sample = max(now, self.last_pub_stamp + min_step)
            pred_yaw = self._gyro_pred_yaw(t_sample)
            if pred_yaw is not None:
                dy_g = wrap_pi(ref_yaw - pred_yaw)
                lim_g = math.radians(0.8)
                if abs(dy_g) > lim_g:
                    ref_yaw = wrap_pi(pred_yaw + math.copysign(lim_g, dy_g))
            self._lo_bounds_expired = False
            cand_source = "vio"
        elif (
            self.use_fusion_ekf
            and self.visual_reloc_fix is not None
            and -0.10 <= (now - self.visual_reloc_fix["t"]) <= self.visual_stale_s
        ):
            vf_s = self.visual_reloc_fix
            no_vr_rst = (
                (self.last_xy_rst_t is None or self.last_xy_rst_t <= vf_s["t"])
                and self.ekf_rst_counts["xy"] == vf_s.get("xy_rst", self.ekf_rst_counts["xy"])
            )
            if no_vr_rst:
                p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
                gy_now = self.gyro_yaw_at(now)
                gy_att = self.gyro_yaw_at(self.ekf_att_t) if self.ekf_att_t is not None else None
                if gy_now is not None and gy_att is not None:
                    ekf_yaw_ref = wrap_pi(self.ekf_yaw + (gy_now - gy_att))
                else:
                    ekf_yaw_ref = self.ekf_yaw
                snap_f = self.fusion_ekf.snapshot()
                ref_xy = [p_ekf_xy[0] + snap_f["dx"], p_ekf_xy[1] + snap_f["dy"]]
                ref_yaw = wrap_pi(ekf_yaw_ref + snap_f["dyaw"])
                min_step_v = min(0.05, 0.5 / max(self.rate_hz, 1.0))
                t_sample = max(now, self.last_pub_stamp + min_step_v)
                cand_source = "visual"
        elif (
            self.allow_lidar
            and self.odom_bridge_max_s > 0.0
            and not self._lo_bounds_expired
            and (
                self.active_source != "none"
                or (
                    self._odom_ever_anchored
                    and self.lidar_odom_fix is not None
                    and self.lidar_odom_fix.get("belly_ok", False)
                    and self._lo_ok_consec >= 2
                    and (now - self._lo_none_since) >= 1.0
                )
            )
            and now >= self.ekf_vel_suspect_until
            and self.lidar_odom_fix is not None
        ):
            lo_f = self.lidar_odom_fix
            lo_age = now - lo_f["t"]
            eff_age_s = lo_f["age_s"] + max(0.0, lo_age)
            no_lo_rst = (
                (self.last_xy_rst_t is None or self.last_xy_rst_t <= lo_f["t"] or lo_f.get("carried", False))
                and self.ekf_rst_counts["xy"] == lo_f.get("xy_rst", self.ekf_rst_counts["xy"])
            )
            if (no_lo_rst
                    and -0.10 <= lo_age <= self.lidar_stale_s
                    and 0.0 <= eff_age_s <= lo_f.get("max_s", self.odom_bridge_max_s)
                    and 0.0 <= lo_f["dist_m"] <= lo_f.get("max_dist", self.odom_bridge_max_dist)
                    and 0.0 < lo_f["sigma_xy"] <= self.odom_bridge_max_std):
                dt_prop = max(0.0, min(lo_age, self.lidar_stale_s))
                d_ex = self.ekf_pos[0] - lo_f["ekf_x"]
                d_ey = self.ekf_pos[1] - lo_f["ekf_y"]
                max_d_ekf = max(0.8, 2.5 * dt_prop + 0.3)
                if math.hypot(d_ex, d_ey) <= max_d_ekf:
                    lx_p = lo_f["x"] + d_ex
                    ly_p = lo_f["y"] + d_ey
                else:
                    lx_p = lo_f["x"] + lo_f["ekf_vx"] * dt_prop
                    ly_p = lo_f["y"] + lo_f["ekf_vy"] * dt_prop
                p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
                gy_now = self.gyro_yaw_at(now)
                gy_att = self.gyro_yaw_at(self.ekf_att_t) if self.ekf_att_t is not None else None
                if gy_now is not None and gy_att is not None:
                    ekf_yaw_ref = wrap_pi(self.ekf_yaw + (gy_now - gy_att))
                else:
                    ekf_yaw_ref = self.ekf_yaw
                if gy_now is not None and lo_f.get("gyaw") is not None:
                    ref_yaw = wrap_pi(lo_f["yaw"] + (gy_now - lo_f["gyaw"]))
                else:
                    ref_yaw = wrap_pi(lo_f["yaw"] + wrap_pi(ekf_yaw_ref - lo_f["ekf_yaw"]))
                if lo_f.get("rank", 3) == 2 and lo_f.get("u_ned") is not None:
                    # Rank-2 local corridor: constrain cross-track along u_ned, anchor along-track to belly/EKF
                    unx, uny = lo_f["u_ned"]
                    cross = unx * (lx_p - p_ekf_xy[0]) + uny * (ly_p - p_ekf_xy[1])
                    ref_xy = [p_ekf_xy[0] + unx * cross, p_ekf_xy[1] + uny * cross]
                else:
                    ref_xy = [lx_p, ly_p]
                min_step_lo = min(0.05, 0.5 / max(self.rate_hz, 1.0))
                t_sample = max(now, self.last_pub_stamp + min_step_lo)
                cand_source = "lidar_odom"

        min_step = min(0.05, 0.5 / max(self.rate_hz, 1.0))
        if self.land_hold:
            p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
            ekf_yaw_ref = self.ekf_yaw
            if self.land_latch is None:
                if self.last_pub_xy is not None and self.last_pub_t is not None and now - self.last_pub_t <= 1.0:
                    # where the last message put the drone, moved on by the EKF since then (zero step)
                    self.land_latch = [self.last_pub_xy[0] + p_ekf_xy[0] - self.last_ekf_xy[0],
                                       self.last_pub_xy[1] + p_ekf_xy[1] - self.last_ekf_xy[1]]
                else:
                    self.land_latch = list(p_ekf_xy)
            ref_xy = list(self.land_latch)
            ref_yaw = ekf_yaw_ref
            t_sample = max(now, self.last_pub_stamp + min_step)
            cand_source = "land"

        if vel_aiding_ok:
            self._last_vel_aid_t = now
        vel_aid_recent = bool(vel_aiding_ok or (0.0 <= (now - self._last_vel_aid_t) <= 1.0))
        eff_holdover_s = self.holdover_vel_s if (vel_aid_recent and self.holdover_s > 0.0) else self.holdover_s
        if cand_source in ("lidar", "lidar_r2", "vio", "visual", "land"):
            self.last_good_source_t = now
            if cand_source != "land":
                self._odom_ever_anchored = True
                self._lo_prev_pos_std = None
                self._lo_max_sig = 0.0
                self._lo_last_age_s = None
        elif cand_source == "none" and (
            self.active_source != "none"
            and eff_holdover_s > 0.0
            and self.last_good_source_t is not None
            and 0.0 < now - self.last_good_source_t <= eff_holdover_s
            and self.last_pub_xy is not None
            and self.last_ekf_xy is not None
        ):
            # Short-outage EKF-propagated continuity at inflated variance (pos_std=1.5 m, q=55):
            # prevents PX4 ev_control.cpp:102 from stopping EV after 400 ms and triggering a hard
            # startEvPosFusion() xy_reset_counter++ step (22 resets in log85) on brief VIO/lidar gaps.
            # Never resurrects from active_source == "none" on a later belly_vel blink!
            p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
            ekf_yaw_ref = self.ekf_yaw
            prev_ix = self.last_pub_xy[0] - self.last_ekf_xy[0]
            prev_iy = self.last_pub_xy[1] - self.last_ekf_xy[1]
            prev_iyaw = wrap_pi(self.last_pub_yaw - self.last_ekf_yaw)
            prev_in = math.hypot(prev_ix, prev_iy)
            # Cap single-tick decay to <= 0.06 m when coming down from land_max_lead=0.60 m (smooth land->holdover)
            decay = max(0.85, 1.0 - 0.06 / max(prev_in, 1e-6)) if prev_in > self.max_lead else 0.85
            ref_xy = [p_ekf_xy[0] + decay * prev_ix, p_ekf_xy[1] + decay * prev_iy]
            ref_yaw = wrap_pi(ekf_yaw_ref + 0.85 * prev_iyaw)
            t_sample = max(now, self.last_pub_stamp + min_step)
            cand_source = "holdover"

        if cand_source == "none":
            if self.active_source != "none":
                self._lo_none_since = now
                self._lo_ok_consec = 0
            self.active_source = "none"
            self.last_good_source_t = None
            self._r2_using_vio = False
            self.hover_hold = False
            self.hover_since = None
            self._prev_hover_calm = False
            self._prev_yaw_inplace = False
            self._log_none(now)
            return None

        # Ensure strictly increasing timestamp_sample (PX4 drops samples < _min_obs_interval_us apart)
        if t_sample <= self.last_pub_stamp + 0.8 * min_step:
            if cand_source in ("lidar", "lidar_r2", "lidar_odom", "visual", "holdover", "land"):
                t_sample = max(now, self.last_pub_stamp + min_step)
            else:
                return None

        # 2. Source transitions / outage recovery -> re-anchor with zero step
        gap = (self.last_pub_t is None) or (now - self.last_pub_t > 0.35)
        r2_vio_toggle = (cand_source == "lidar_r2" and self.active_source == "lidar_r2"
                         and self._r2_using_vio != bool(vio_r2_fresh))
        lo_cur_rank = int(self.lidar_odom_fix.get("rank", 3)) if self.lidar_odom_fix is not None else 3
        lo_rank_toggle = (cand_source == "lidar_odom" and self.active_source == "lidar_odom"
                          and self._lo_prev_rank != lo_cur_rank)
        c_norm = math.hypot(self.corr_xy[0], self.corr_xy[1])
        speed_xy_now = math.hypot(self.ekf_vel[0], self.ekf_vel[1])
        # Hands-off XY hover (manual/hold modes only, not OFFBOARD/MISSION/RTL):
        # live roll/pitch sticks centred & low horizontal speed (with 0.15/0.22 m/s hysteresis to avoid chatter).
        # Pure yaw-stick rotation keeps hover_calm active so sudden lidar clutter jumps are damped instead of yanking XY.
        spd_calm_lim = 0.22 if self._prev_hover_calm else 0.15
        hover_calm = (
            not self.auto_nav
            and self.rc_t is not None
            and 0.0 <= (now - self.rc_t) <= 1.0
            and self.xy_sticks_centred
            and speed_xy_now < spd_calm_lim
        )
        vio_of_guard = (
            cand_source == "vio"
            and vs is not None and vs["q"] >= 80
            and self.last_vio_phys_err is not None and self.last_vio_phys_err <= 0.25
            and (now < self.ekf_vel_suspect_until or -0.25 <= (vs["stamp"] - self._early_of_t) <= 1.5)
        )
        if cand_source in ("lidar", "lidar_r2"):
            v_eff = min(self.v_nudge_max, self.v_nudge + self.v_nudge_gain * c_norm)
        elif cand_source == "visual":
            # Opt-in FusionEKF visual relocalization: strictly <= 0.05 m/s gentle pull
            v_eff = min(self.v_nudge, 0.05)
        elif cand_source == "land":
            v_eff = self.land_v
        elif cand_source == "vio":
            v_vio_max = min(self.v_nudge_max, 0.25)
            if vio_of_guard:
                # Immediately match aliased-OF pull rate (up to v_vio_max=0.25 m/s) so pub tracks
                # truthful F=ma-verified VIO instead of spilling 10-15 cm into corr_xy (#153/#155).
                v_eff = v_vio_max
            else:
                v_eff = min(v_vio_max, self.v_nudge + 0.5 * self.v_nudge_gain * c_norm) if not hover_calm else self.v_nudge
        else:
            v_eff = self.v_nudge
        v_corr = (min(v_eff, self.v_corr_hover)
                  if (hover_calm and not vio_of_guard and cand_source in ("lidar", "lidar_r2", "vio", "lidar_odom", "visual"))
                  else v_eff)
        hover_calm_entered = False
        if cand_source == "holdover":
            self.corr_xy = [0.0, 0.0]
            self.corr_yaw = 0.0
            self.active_source = "holdover"
            self._r2_using_vio = False
            self._prev_hover_calm = False
            dt = 0.0
        elif cand_source != self.active_source or gap or r2_vio_toggle or lo_rank_toggle:
            # Continuity anchor: match EKF after a gap, or last published pose on live handoff
            if not gap and self.last_pub_xy is not None:
                # Propagate last_pub_xy by EKF motion since last tick so handoff is seamless
                dx_e = p_ekf_xy[0] - self.last_ekf_xy[0]
                dy_e = p_ekf_xy[1] - self.last_ekf_xy[1]
                anchor_xy = [self.last_pub_xy[0] + dx_e, self.last_pub_xy[1] + dy_e]
                anchor_yaw = wrap_pi(self.last_pub_yaw + wrap_pi(ekf_yaw_ref - self.last_ekf_yaw))
                if cand_source in ("lidar", "lidar_r2"):
                    rx_e = ref_xy[0] - p_ekf_xy[0]
                    ry_e = ref_xy[1] - p_ekf_xy[1]
                    r2_e = rx_e * rx_e + ry_e * ry_e
                    if r2_e > 1e-12:
                        dot_ar = (anchor_xy[0] - p_ekf_xy[0]) * rx_e + (anchor_xy[1] - p_ekf_xy[1]) * ry_e
                        if dot_ar < 0.0:
                            proj = dot_ar / r2_e
                            anchor_xy = [anchor_xy[0] - proj * rx_e, anchor_xy[1] - proj * ry_e]
                    if wrap_pi(anchor_yaw - ekf_yaw_ref) * wrap_pi(ref_yaw - ekf_yaw_ref) < 0.0:
                        anchor_yaw = ekf_yaw_ref
            else:
                anchor_xy = list(p_ekf_xy)
                anchor_yaw = ekf_yaw_ref

            if cand_source == "vio":
                # Re-anchor VIO transform at vs["stamp"] so (vs + vio_prop) equals anchor_xy/anchor_yaw at now
                # Heading: the last lidar heading carried by the gyro, like on_vio_pose and lidar_r2. With the EKF's heading
                # here, an EKF still 6-17 deg off after a lidar relock got VIO rejected ("ydrift") 0.4 s after every takeover,
                # in a 2.6 s loop with 25 good features (sess 20261223_164353, 20261220_161906, 20261219_202902).
                vs = self.vio_state
                if "p_L" in vs and "R_BL" in vs:
                    pred_yaw_v = self._gyro_pred_yaw(vs["stamp"])
                    self._align_vio(
                        vs["p_L"], vs["R_BL"], vs["stamp"], now,
                        target_xy=[anchor_xy[0] - vio_prop[0], anchor_xy[1] - vio_prop[1]],
                        target_yaw=pred_yaw_v if pred_yaw_v is not None else wrap_pi(anchor_yaw - vio_prop[2]),
                        clear_vel=False,
                    )
                    ref_xy = list(anchor_xy)
                    # the difference to the EKF goes into corr_yaw and is slewed out, as for a lidar fix
                    ref_yaw = wrap_pi(pred_yaw_v + vio_prop[2]) if pred_yaw_v is not None else anchor_yaw
                self.corr_xy = [ref_xy[0] - anchor_xy[0], ref_xy[1] - anchor_xy[1]]
                self.corr_yaw = wrap_pi(ref_yaw - anchor_yaw)
                self._r2_using_vio = False
            elif cand_source == "lidar_r2":
                # Re-align background VIO when entering lidar_r2 or recovering from vio_need_reanchor
                if vio_r2_fresh and vs is not None and "p_L" in vs and "R_BL" in vs:
                    if gap or cand_source != self.active_source or self.vio_need_reanchor or self.vio_off is None:
                        pred_yaw_r2 = self._gyro_pred_yaw(vs["stamp"])
                        self._align_vio(
                            vs["p_L"], vs["R_BL"], vs["stamp"], now,
                            target_xy=[anchor_xy[0] - vio_prop[0], anchor_xy[1] - vio_prop[1]],
                            target_yaw=pred_yaw_r2 if pred_yaw_r2 is not None else wrap_pi(anchor_yaw - vio_prop[2]),
                            clear_vel=False,
                        )
                        self.vio_need_reanchor = False
                        unx, uny = lf["u_ned"]
                        cross = unx * (lx_p - anchor_xy[0]) + uny * (ly_p - anchor_xy[1])
                        ref_xy = [anchor_xy[0] + unx * cross, anchor_xy[1] + uny * cross]
                elif not gap and cand_source == self.active_source and not vio_r2_fresh:
                    # VIO dropped during lidar_r2: drop stale along-corridor offset, keep cross-track continuity
                    unx, uny = lf["u_ned"]
                    c_anc = unx * (anchor_xy[0] - p_ekf_xy[0]) + uny * (anchor_xy[1] - p_ekf_xy[1])
                    anchor_xy = [p_ekf_xy[0] + unx * c_anc, p_ekf_xy[1] + uny * c_anc]
                self.corr_xy = [ref_xy[0] - anchor_xy[0], ref_xy[1] - anchor_xy[1]]
                self.corr_yaw = wrap_pi(ref_yaw - anchor_yaw)
                self._r2_using_vio = bool(vio_r2_fresh)
            else:
                # Keep absolute lidar map anchor; absorb initial EKF drift into corr_xy and slew it out
                self.corr_xy = [ref_xy[0] - anchor_xy[0], ref_xy[1] - anchor_xy[1]]
                self.corr_yaw = wrap_pi(ref_yaw - anchor_yaw)
                self._r2_using_vio = False

            if cand_source != self.active_source or gap:
                self.reanchors += 1
            else:
                self.vio_reanchors += 1
            self.active_source = cand_source
            dt = 0.0
        else:
            if cand_source != "lidar_r2":
                self._r2_using_vio = False
            dt = max(1e-3, min(now - self.last_pub_t, 0.5))
            if (hover_calm and not self._prev_hover_calm
                    and cand_source in ("lidar", "lidar_r2")
                    and c_norm > 0.35 and self.last_pub_xy is not None):
                # Pilot just came to a hands-off hover while a large unpaid lidar relock offset (> 0.35 m)
                # was still draining: fold open innovation back into corr_xy so EKF stops rubber-banding
                # the drone sideways. Smaller offsets (<= 0.35 m) and VIO use Step 3 slew-limiting cleanly.
                self.corr_xy = [ref_xy[0] - p_ekf_xy[0], ref_xy[1] - p_ekf_xy[1]]
                c_norm = math.hypot(self.corr_xy[0], self.corr_xy[1])
                hover_calm_entered = True
            # Slew unpaid offset corr_xy -> 0 at <= v_corr (fast while moving, gentle <= v_corr_hover while hovering)
            if c_norm > 1e-6:
                s = min(c_norm, v_corr * dt)
                self.corr_xy[0] -= self.corr_xy[0] / c_norm * s
                self.corr_xy[1] -= self.corr_xy[1] / c_norm * s
            if abs(self.corr_yaw) > 1e-6:
                ys = min(abs(self.corr_yaw), self.yaw_nudge * dt)
                self.corr_yaw -= math.copysign(ys, self.corr_yaw)

        self._prev_hover_calm = bool(hover_calm)
        self._lo_prev_rank = lo_cur_rank if cand_source == "lidar_odom" else 3
        pub_xy = [ref_xy[0] - self.corr_xy[0], ref_xy[1] - self.corr_xy[1]]
        pub_yaw = wrap_pi(ref_yaw - self.corr_yaw)

        # 3. Safety rate-limit on innovation relative to EKF (prevents any sub-threshold glitch step)
        if not gap and dt > 0.0 and self.last_pub_xy is not None and self.last_ekf_xy is not None:
            if not hover_calm_entered:
                e_x = pub_xy[0] - p_ekf_xy[0]
                e_y = pub_xy[1] - p_ekf_xy[1]
                ep_x = self.last_pub_xy[0] - self.last_ekf_xy[0]
                ep_y = self.last_pub_xy[1] - self.last_ekf_xy[1]
                de_x, de_y = e_x - ep_x, e_y - ep_y
                de_norm = math.hypot(de_x, de_y)
                pub_step = math.hypot(pub_xy[0] - self.last_pub_xy[0], pub_xy[1] - self.last_pub_xy[1])
                # While hovering hands-off, absorb sudden ref teleport jumps (> 0.12 m, e.g. vertical climb changing
                # 2D lidar slice) into corr_xy at v_corr instead of yanking the drone sideways; normal hover drift
                # (<= 0.12 m/tick) uses strict dt-scaled v_eff * dt so innovation rate never exceeds v_eff even under
                # hover jitter or high tick rates, while still crossing zero smoothly out of any wrong-sign innovation.
                hover_jump = bool(hover_calm and cand_source in ("lidar", "lidar_r2", "vio", "lidar_odom", "visual") and pub_step > 0.12)
                max_step = (v_corr * dt) if hover_jump else (v_eff * dt)
                if de_norm > max_step:
                    # Allow innovation to shrink when EKF converges toward a steady pub_xy
                    e_norm = math.hypot(e_x, e_y)
                    ep_norm = math.hypot(ep_x, ep_y)
                    ekf_converged = (
                        e_norm <= ep_norm
                        and not hover_jump
                        and (e_x * ep_x + e_y * ep_y) >= 0.0
                        and pub_step <= max_step + 1e-6
                    )
                    if not ekf_converged:
                        scale = max_step / de_norm
                        e_x = ep_x + de_x * scale
                        e_y = ep_y + de_y * scale
                        pub_xy = [p_ekf_xy[0] + e_x, p_ekf_xy[1] + e_y]
                        self.corr_xy = [ref_xy[0] - pub_xy[0], ref_xy[1] - pub_xy[1]]

            # Always enforce yaw rate limit (even on hover_calm_entered rising edge!)
            ey_now = wrap_pi(pub_yaw - ekf_yaw_ref)
            ey_prev = wrap_pi(self.last_pub_yaw - self.last_ekf_yaw)
            dey = wrap_pi(ey_now - ey_prev)
            max_ystep = self.yaw_nudge * dt
            if abs(dey) > max_ystep:
                if not (abs(ey_now) <= abs(ey_prev) and ey_now * ey_prev >= 0.0):
                    ey_now = wrap_pi(ey_prev + math.copysign(max_ystep, dey))
                    pub_yaw = wrap_pi(ekf_yaw_ref + ey_now)
                    self.corr_yaw = wrap_pi(ref_yaw - pub_yaw)

        # Prevent large folded corr_xy + ref jitter from flipping innovation onto the wrong side of EKF
        # (log26 Seg 6: 57 wrong-sign ticks when corr_y=-0.556 overshot ref_y-ekf_y=-0.40 -> pub_y=+0.10).
        if (cand_source in ("lidar", "lidar_r2", "vio", "lidar_odom", "visual")
                and not (cand_source == "lidar_odom" and lo_cur_rank == 2)
                and math.hypot(self.corr_xy[0], self.corr_xy[1]) > 0.02):
            rx_e = ref_xy[0] - p_ekf_xy[0]
            ry_e = ref_xy[1] - p_ekf_xy[1]
            r2_e = rx_e * rx_e + ry_e * ry_e
            if r2_e > 1e-6:
                px_e = pub_xy[0] - p_ekf_xy[0]
                py_e = pub_xy[1] - p_ekf_xy[1]
                dot_pr = px_e * rx_e + py_e * ry_e
                if dot_pr < 0.0:
                    proj = dot_pr / r2_e
                    pub_xy = [pub_xy[0] - proj * rx_e, pub_xy[1] - proj * ry_e]
                    self.corr_xy = [ref_xy[0] - pub_xy[0], ref_xy[1] - pub_xy[1]]

        # 4. Cap maximum lead ahead of EKF so EKF2 innovation gate never rejects/resets
        e_x = pub_xy[0] - p_ekf_xy[0]
        e_y = pub_xy[1] - p_ekf_xy[1]
        e_norm = math.hypot(e_x, e_y)
        if cand_source == "land":
            max_lead = self.land_max_lead
        elif cand_source == "holdover" and self.last_pub_xy is not None and self.last_ekf_xy is not None:
            prev_lead = math.hypot(self.last_pub_xy[0] - self.last_ekf_xy[0],
                                   self.last_pub_xy[1] - self.last_ekf_xy[1])
            max_lead = max(self.max_lead, min(self.land_max_lead, prev_lead))
        elif cand_source == "visual":
            max_lead = min(self.max_lead, 0.25)
        else:
            max_lead = self.max_lead
        if e_norm > max_lead:
            scale = max_lead / e_norm
            pub_xy = [p_ekf_xy[0] + e_x * scale, p_ekf_xy[1] + e_y * scale]
            self.corr_xy = [ref_xy[0] - pub_xy[0], ref_xy[1] - pub_xy[1]]
            e_norm = max_lead

        ey_now = wrap_pi(pub_yaw - ekf_yaw_ref)
        if abs(ey_now) > self.max_yaw_lead:
            pub_yaw = wrap_pi(ekf_yaw_ref + math.copysign(self.max_yaw_lead, ey_now))
            self.corr_yaw = wrap_pi(ref_yaw - pub_yaw)

        # 5. Hover-hold mode: smaller variance on good rank-3 lidar while still & level
        speed_xy = math.hypot(self.ekf_vel[0], self.ekf_vel[1])
        rc_ok = (self.rc_t is None or now - self.rc_t > 1.0) or self.sticks_centred
        spd_thr = self.hover_speed * (1.5 if self.hover_hold else 1.0)
        hover_cond = (
            self.active_source == "lidar"
            and not lidar_in_grace
            and rc_ok
            and speed_xy < spd_thr
            and self.ekf_tilt_deg < self.hover_tilt_deg
            and abs(self.ekf_yaw_rate) < math.radians(10.0)
            and lf is not None
            and lf["rank"] == 3
            and lf["n"] >= self.hover_min_pts
            and lf["inl"] >= self.hover_min_inl
        )
        if hover_cond:
            if self.hover_since is None:
                self.hover_since = now
            if now - self.hover_since >= self.hover_settle_s:
                self.hover_hold = True
        else:
            self.hover_since = None
            self.hover_hold = False

        if self.hover_hold:
            self._prev_yaw_inplace = False
            pos_std, yaw_std = self.pos_std_hover, self.yaw_std_hover
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        elif self.active_source in ("lidar", "lidar_r2"):
            rc_xy_ok = (self.rc_t is None or now - self.rc_t > 1.0) or self.xy_sticks_centred
            yaw_thr = math.radians(6.0 if self._prev_yaw_inplace else 10.0)
            yaw_inplace = (
                not self.auto_nav
                and rc_xy_ok
                and speed_xy < 0.25
                and abs(self.ekf_yaw_rate) >= yaw_thr
                and now >= self.ekf_vel_suspect_until
            )
            self._prev_yaw_inplace = bool(yaw_inplace)
            if self.active_source == "lidar":
                if yaw_inplace and self.pos_std_lidar_yaw > 0.0:
                    # Relax lidar XY pull during manual in-place yaw while keeping yaw_std tight (log31 Turn #1):
                    # avoids +260 ms delayed-horizon EKF position phase-lag limit cycles while belly_vel/OF hold XY.
                    pos_std = max(self.pos_std_lidar, self.pos_std_lidar_yaw)
                elif lidar_in_grace:
                    pos_std = max(self.pos_std_lidar, 0.35)
                elif (lf is not None and lf["inl"] >= 0.85 and lf["n"] >= 60
                        and (abs(self.ekf_yaw_rate) < math.radians(15.0) or self.gyro_t is not None)):
                    pos_std = min(self.pos_std_lidar, 0.16)
                elif lf is not None and lf["inl"] >= 0.80 and lf["n"] >= 45 and abs(self.ekf_yaw_rate) < math.radians(15.0):
                    pos_std = min(self.pos_std_lidar, 0.18)
                elif lf is not None and lf["inl"] >= 0.75 and lf["n"] >= 36:
                    pos_std = min(self.pos_std_lidar, 0.20)
                elif lf is not None and (lf.get("sparse_r3", False) or lf.get("partial_overlap", False)):
                    pos_std = max(self.pos_std_lidar, 0.28)
                else:
                    pos_std = self.pos_std_lidar
                yaw_std = self.yaw_std_lidar
                pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
            else:
                if yaw_inplace and self.pos_std_lidar_yaw > 0.0:
                    std_c = max(self.pos_std_lidar, self.pos_std_lidar_yaw)
                else:
                    std_c = min(self.pos_std_lidar, 0.20) if (lf is not None and lf["inl"] >= 0.75 and lf["n"] >= 36) else self.pos_std_lidar
                std_u = min(self.pos_std_vio, self.pos_std_r2_vio) if self._r2_using_vio else self.pos_std_r2_unconstrained
                unx, uny = self._last_r2_uned
                pos_var_xy = [(unx * std_c) ** 2 + (uny * std_u) ** 2,
                              (uny * std_c) ** 2 + (unx * std_u) ** 2]
                pos_std = math.sqrt(0.5 * (pos_var_xy[0] + pos_var_xy[1]))
                yaw_std = self.yaw_std_lidar
        elif self.active_source == "visual":
            self._prev_yaw_inplace = False
            vf_s = self.visual_reloc_fix
            snap_f = self.fusion_ekf.snapshot()
            sig_v = max(float(vf_s["std_xy"]) if vf_s is not None else 0.25, float(snap_f["std_xy"]), 0.20)
            pos_std = min(0.55, sig_v)
            yaw_std = max(0.08, min(0.30, float(snap_f["std_yaw"])))
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        elif self.active_source == "lidar_odom":
            self._prev_yaw_inplace = False
            lo_f = self.lidar_odom_fix
            sig_lo = float(lo_f["sigma_xy"]) if (lo_f is not None and math.isfinite(float(lo_f["sigma_xy"]))) else 0.55
            if lo_f is not None and lo_f.get("rank", 3) == 2 and lo_f.get("u_ned") is not None:
                # Rank-2 local corridor: higher pos_std than rank-3, strictly capped <= odom_bridge_max_std
                std_c = max(0.45, min(self.odom_bridge_max_std, sig_lo * 1.15))
                std_u = (max(0.70, min(self.odom_bridge_max_std, sig_lo * 1.40))
                         if vel_aid_recent else self.odom_bridge_max_std)
                unx, uny = lo_f["u_ned"]
                pos_var_xy = [(unx * std_c) ** 2 + (uny * std_u) ** 2,
                              (uny * std_c) ** 2 + (unx * std_u) ** 2]
                pos_std = min(self.odom_bridge_max_std, math.sqrt(0.5 * (pos_var_xy[0] + pos_var_xy[1])))
                yaw_std = 0.25
            else:
                pos_std = max(0.38, min(self.odom_bridge_max_std, sig_lo))
                yaw_std = 0.22
                pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
            # Keep lidar_odom pos_std monotonically non-decreasing across a bridge session
            if self._lo_prev_pos_std is not None and pos_std < self._lo_prev_pos_std:
                target_std = min(self.odom_bridge_max_std, self._lo_prev_pos_std)
                scale_v = (target_std / max(pos_std, 1e-6)) ** 2
                max_v = self.odom_bridge_max_std ** 2
                pos_var_xy = [min(max_v, pos_var_xy[0] * scale_v), min(max_v, pos_var_xy[1] * scale_v)]
                pos_std = target_std
            self._lo_prev_pos_std = pos_std
        elif self.active_source == "holdover":
            self._prev_yaw_inplace = False
            pos_std, yaw_std = self.pos_std_holdover, self.yaw_std_holdover
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        elif self.active_source == "land":
            self._prev_yaw_inplace = False
            pos_std, yaw_std = self.pos_std_land, self.yaw_std_holdover   # yaw = the EKF's own: no pull
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        else:
            self._prev_yaw_inplace = False
            pos_std, yaw_std = self.pos_std_vio, self.yaw_std_vio
            if vio_of_guard:
                # Stiffen EV_pos immediately on early_of_guard or ekf_suspect (var 0.0225 vs 0.1225 m^2 = 5.4x)
                # while keeping max_lead=0.25 m well inside EKF2_EVP_GATE=3.0 (test_ratio <= 0.53).
                pos_std = min(pos_std, 0.15)
            elif (vs is not None and vs["q"] >= 80
                    and self.last_vio_phys_err is not None and self.last_vio_phys_err <= 0.12):
                # F=ma-verified healthy VIO reduces acceleration tracking lag from ~5 cm to ~2 cm.
                pos_std = min(pos_std, 0.22)
            elif vs is not None and vs["q"] < 70:
                # Dim-room low-feature VIO (n=5..6 -> q=50..66): keep continuous EV_pos with gentler weight.
                pos_std = max(pos_std, 0.45)
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        if self.active_source == "holdover":
            qual = 55
        elif self.active_source == "lidar_odom":
            span_s = max(self.odom_bridge_max_std - 0.38, 1e-3)
            frac_s = max(0.0, min(1.0, (pos_std - 0.38) / span_s))
            qual = int(round(75.0 - 20.0 * frac_s))
        else:
            qual = 100

        # 6. Save state and build payload (reset_counter ALWAYS 0; height = EKF z, var 100)
        self.last_pub_t = now
        self.last_pub_stamp = t_sample
        self.last_pub_xy = list(pub_xy)
        self.last_pub_yaw = pub_yaw
        self.last_ekf_xy = list(p_ekf_xy)
        self.last_ekf_yaw = ekf_yaw_ref
        if self.active_source == "vio" and self.vio_state["stamp"] > self.vio_last_pub_stamp:
            self.vio_last_pub_stamp = self.vio_state["stamp"]
        self.pub_count += 1

        corr_m = math.hypot(self.corr_xy[0], self.corr_xy[1])
        q_wxyz = quat_from_rpy_wxyz(self.ekf_roll, self.ekf_pitch, pub_yaw)
        out = {
            "t": now,
            "stamp": t_sample,
            "source": self.active_source,
            "hover_hold": self.hover_hold,
            "pos": [pub_xy[0], pub_xy[1], self.ekf_pos[2]],
            "pos_var": [pos_var_xy[0], pos_var_xy[1], 100.0],
            "q": q_wxyz,
            "ori_var": [0.25, 0.25, yaw_std * yaw_std],
            "vel": [NAN, NAN, NAN],
            "vel_var": [NAN, NAN, NAN],
            "reset_counter": 0,
            "quality": qual,
            "pos_std": pos_std,
            "yaw_std": yaw_std,
            "corr_m": corr_m,
            "innov_m": e_norm,
            "ref_xy": list(ref_xy),
            "ref_yaw": ref_yaw,
            "ekf_xy": list(p_ekf_xy),
            "pub_yaw": pub_yaw,
            "reanchors": self.reanchors,
            "vio_age": vio_age,
        }
        self.last_out = out
        if self.log is not None:
            vq = self.vio_state["q"] if self.vio_state is not None else -1
            vw = self.vio_state["why"] if self.vio_state is not None else ""
            lr = lf["rank"] if lf is not None else -1
            li = lf["inl"] if lf is not None else 0.0
            self.log.write(
                "%.3f,%.3f,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%d,%.2f,%d,%s,%d\n"
                % (
                    now, t_sample, self.active_source, int(self.hover_hold),
                    p_ekf_xy[0], p_ekf_xy[1], ekf_yaw_ref,
                    ref_xy[0], ref_xy[1], ref_yaw,
                    pub_xy[0], pub_xy[1], pub_yaw,
                    pos_std, yaw_std, corr_m, e_norm,
                    lr, li, vq, vw, self.reanchors,
                )
            )
        return out


def _map_occ_bbox(gmap):
    """Return cached (xmin, xmax, ymin, ymax, has_occ) world bounding box of occupied cells in gmap."""
    bbox = getattr(gmap, "_occ_bbox", None)
    if bbox is not None:
        return bbox
    ys, xs = np.nonzero(gmap.occ)
    if len(xs) == 0:
        bbox = (0.0, 0.0, 0.0, 0.0, False)
    else:
        ox, oy, res = float(gmap.origin[0]), float(gmap.origin[1]), float(gmap.res)
        bbox = (
            ox + float(xs.min()) * res,
            ox + float(xs.max()) * res,
            oy + float(ys.min()) * res,
            oy + float(ys.max()) * res,
            True,
        )
    try:
        gmap._occ_bbox = bbox
    except Exception:  # noqa: BLE001
        pass
    return bbox


def _scan_overlaps_map_bbox(gmap, L, prior_ekf, search_xy, search_yaw_deg, min_overlap=12):
    """Fast O(N) check whether enough scan points can reach gmap's occupied bbox inside the search window.
    Skips wasted grid searches when flying outside the mapped room without missing re-entry relocks."""
    if gmap is None or L is None or len(L) < int(min_overlap) or prior_ekf is None:
        return False
    x0, x1, y0, y1, has_occ = _map_occ_bbox(gmap)
    if not has_occ:
        return False
    px, py, pyaw = float(prior_ekf[0]), float(prior_ekf[1]), float(prior_ekf[2])
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pyaw)):
        return False
    L_arr = np.asarray(L, dtype=np.float64)
    if L_arr.ndim != 2 or L_arr.shape[1] < 2 or len(L_arr) < int(min_overlap):
        return False
    Lx, Ly = L_arr[:, 0], L_arr[:, 1]
    fin = np.isfinite(Lx) & np.isfinite(Ly)
    if int(np.sum(fin)) < int(min_overlap):
        return False
    Lx, Ly = Lx[fin], Ly[fin]
    max_r = float(np.max(np.hypot(Lx, Ly)))
    rot_pad = min(4.0, max_r * math.sin(min(math.radians(abs(float(search_yaw_deg))), 0.5 * math.pi)))
    pad = abs(float(search_xy)) + rot_pad + 0.6
    c, s = math.cos(pyaw), math.sin(pyaw)
    wx = c * Lx - s * Ly + px
    wy = s * Lx + c * Ly + py
    in_box = (wx >= x0 - pad) & (wx <= x1 + pad) & (wy >= y0 - pad) & (wy <= y1 + pad)
    return int(np.sum(in_box)) >= int(min_overlap)


def _should_lidar_search(need_search, fix, local_relock_ok, min_inl, min_pts):
    """Return True only when local ICP needs a wider grid search.
    When already locked (not need_search), never burn CPU or risk corridor-alias hijacking on a
    wide search while local ICP already holds a valid rank-3 lock, a well-conditioned high-inl
    sparse rank-3 lock (n >= 18, inl >= 0.65, lxy0 >= 1.5*thr), OR a valid oriented rank-2
    corridor lock (u_perp finite, inl >= max(min_inl, 0.55), n >= 16: log26/log27/log31/Mode 7 #135)."""
    if need_search:
        return not local_relock_ok
    if fix is None:
        return True
    rk = fix.get("rank", 0)
    if rk < 2:
        return True
    inl_v = float(fix.get("inl", 0.0))
    n_v = int(fix.get("n", 0))
    if rk == 2:
        up = fix.get("u_perp")
        if up is None:
            return True
        try:
            if not (math.isfinite(float(up[0])) and math.isfinite(float(up[1]))):
                return True
        except (TypeError, ValueError, IndexError):
            return True
        lxy = fix.get("lxy")
        if lxy is not None:
            try:
                if not (math.isfinite(float(lxy[1])) and float(lxy[1]) >= 10.0):
                    return True
            except (TypeError, ValueError, IndexError):
                return True
        return inl_v < max(min_inl, 0.55) or n_v < min(min_pts, 16)
    if inl_v < min_inl:
        return True
    if n_v >= min_pts:
        return False
    # Locked high-confidence sparse rank-3 (log31 hallway): skip search when geometry is verified
    if n_v >= min(min_pts, 18) and inl_v >= max(min_inl, 0.65):
        lxy = fix.get("lxy")
        thr = fix.get("thr")
        if lxy is not None and thr is not None:
            try:
                l0_f, thr_f = float(lxy[0]), float(thr)
                if math.isfinite(l0_f) and math.isfinite(thr_f) and thr_f > 0.0 and l0_f >= 1.5 * thr_f:
                    return False
            except (TypeError, ValueError, IndexError):
                pass
    return True


def _accept_search_fix(need_search, fix, fix_s, prior_ekf, min_inl, min_pts=24):
    """Decide whether a grid-search ICP fix should replace the local ICP fix.
    When locked (not need_search), guard against false corridor aliases regardless of whether local ICP
    returned rank-3, rank-2, or None by requiring fix_s to stay within 0.35 m and 8 deg of prior_ekf
    (plus >= +0.08 inl when local ICP already has a valid rank-3 lock with n >= min_pts)."""
    if fix_s is None:
        return False
    ps = fix_s.get("pose")
    if ps is None or not all(math.isfinite(float(v)) for v in ps[:3]):
        return False
    inl_s = float(fix_s.get("inl", 0.0))
    if not math.isfinite(inl_s):
        return False
    if not need_search:
        dxy = math.hypot(float(ps[0]) - float(prior_ekf[0]), float(ps[1]) - float(prior_ekf[1]))
        da = abs(wrap_pi(float(ps[2]) - float(prior_ekf[2])))
        if not (math.isfinite(dxy) and math.isfinite(da)) or dxy > 0.35 or da > math.radians(8.0):
            return False
        local_valid_r3 = (
            fix is not None and fix.get("rank", 0) == 3
            and fix.get("inl", 0.0) >= min_inl
            and fix.get("n", 0) >= min_pts
        )
        if local_valid_r3 and inl_s < fix.get("inl", 0.0) + 0.08:
            return False
    if fix is None:
        return True
    # Prefer a fix that meets min_pts over an unusable n < min_pts local fix
    fix_ok_n = int(fix.get("n", 0) >= min_pts)
    srch_ok_n = int(fix_s.get("n", 0) >= min_pts)
    return (srch_ok_n, fix_s.get("rank", 0), inl_s) > (fix_ok_n, fix.get("rank", 0), float(fix.get("inl", 0.0)))


def _extract_fix_pierce(fix):
    """Extract scalar polar pierce fraction from a scan_loc fix dict, or None if absent/invalid."""
    if not isinstance(fix, dict):
        return None
    pol = fix.get("polar")
    if not isinstance(pol, dict):
        return None
    raw = pol.get("pierce", pol.get("polar_pierce"))
    if raw is None:
        return None
    try:
        v = float(raw)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _try_multihyp_icp(scan_loc_mod, gmap, L, prior_ekf, fix, min_inl=0.50, min_pts=24, need_search=False):
    """Safely invoke scan_loc.icp_multihyp + scan_loc.accept_partial_overlap via getattr when available.

    Skips whenever standard local ICP already holds a valid lock (rank-3, sparse rank-3, OR rank-2
    corridor lock via _should_lidar_search). Enforces dxy <= 1.15 m, da <= 18 deg, pierce <= 0.20,
    rank == 3, and tags verified partial-overlap results with verified_partial_ok=True for on_lidar_fix().
    Gracefully no-ops if scan_loc does not yet expose the Worker 2A helpers.
    """
    if scan_loc_mod is None or gmap is None or L is None or len(L) < 14 or prior_ekf is None:
        return fix
    # Skip if standard ICP already holds a valid rank-3, sparse rank-3, or rank-2 corridor lock
    if not _should_lidar_search(bool(need_search), fix, False, min_inl, min_pts):
        return fix
    try:
        prx, pry, pryaw = float(prior_ekf[0]), float(prior_ekf[1]), float(prior_ekf[2])
    except (TypeError, ValueError, IndexError):
        return fix
    if not (math.isfinite(prx) and math.isfinite(pry) and math.isfinite(pryaw)):
        return fix
    mh_fn = getattr(scan_loc_mod, "icp_multihyp", None)
    if mh_fn is None:
        return fix
    try:
        res = mh_fn(L, gmap, prior_ekf, gates=(0.90, 0.45, 0.20), kernel="gm",
                    l_char=2.0, compute_polar=True, lam_pierce=0.45)
    except Exception:  # noqa: BLE001
        return fix
    if res is None or res.get("pose") is None or int(res.get("rank", 0)) < 3:
        return fix
    try:
        rp = res["pose"]
        rx, ry, ryaw = float(rp[0]), float(rp[1]), float(rp[2])
    except (TypeError, ValueError, IndexError):
        return fix
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(ryaw)):
        return fix
    dxy = math.hypot(rx - prx, ry - pry)
    da = abs(wrap_pi(ryaw - pryaw))
    if dxy > 1.15 or da > math.radians(18.0):
        return fix
    pierce = _extract_fix_pierce(res)
    if res.get("polar") is not None and (pierce is None or pierce > 0.20):
        return fix
    accept_fn = getattr(scan_loc_mod, "accept_partial_overlap", None)
    if accept_fn is not None:
        try:
            ok_po = bool(accept_fn(res, polar=res.get("polar"), min_inl=min_inl))
        except TypeError:
            ok_po = bool(accept_fn(res))
        except Exception:  # noqa: BLE001
            ok_po = False
        if not ok_po:
            return fix
    else:
        if float(res.get("inl", 0.0)) < min_inl or int(res.get("n", 0)) < min(min_pts, 14):
            return fix
    # For partial-overlap matches (inl < min_inl), strictly verify all 5 metrics before tagging verified_partial_ok
    inl_r = float(res.get("inl", 0.0))
    if inl_r < float(min_inl):
        try:
            nd10 = float(res.get("n_d10", 0))
            iv = float(res.get("inl_vis", 0.0))
            mr = float(res.get("med_res", 1e9))
        except (TypeError, ValueError):
            return fix
        if (pierce is None or pierce > 0.20
                or not (math.isfinite(nd10) and nd10 >= 14.0)
                or not (math.isfinite(iv) and iv >= 0.65)
                or not (math.isfinite(mr) and 0.0 <= mr <= 0.075)):
            return fix
    res_out = dict(res)
    res_out["verified_partial_ok"] = True
    if fix is None:
        return res_out
    new_key = (1, int(res_out.get("rank", 0)), float(res_out.get("inl", 0.0)))
    old_key = (int(bool(fix.get("verified_partial_ok", False))), int(fix.get("rank", 0)), float(fix.get("inl", 0.0)))
    if new_key > old_key:
        return res_out
    return fix


def _try_submap_global_relock(scan_loc_mod, local_odom, gmap, prior_map, min_inl=0.50,
                              xy_win=2.4, yaw_win_deg=30.0, min_kfs=4, map_to_ekf=None):
    """Export dense rigid local submap (~360 pts) and relocalize against global GridMap via getattr.

    Requires len(local_odom.kfs) >= min_kfs (4) when kfs is exposed. When map_to_ekf is supplied and
    local_odom.cur_pose is finite, uses local_odom's map-FLU pose as the search prior instead of
    drifted EKF pose (Minor 5). Gracefully returns None if Worker 2A helpers are unavailable.
    """
    if scan_loc_mod is None or local_odom is None or gmap is None:
        return None
    kfs = getattr(local_odom, "kfs", None)
    if kfs is not None and len(kfs) < int(min_kfs):
        return None
    export_fn = getattr(local_odom, "export_rigid_submap", None)
    reloc_fn = getattr(scan_loc_mod, "relocalize_submap_to_global", None)
    if export_fn is None or reloc_fn is None:
        return None
    prior_use = prior_map
    cur_lo = getattr(local_odom, "cur_pose", None)
    if map_to_ekf is not None and cur_lo is not None:
        try:
            # local_odom.cur_pose is in EKF-FLU -> convert to EKF-NED -> convert to map-FLU
            lo_ned = (float(cur_lo[0]), -float(cur_lo[1]), wrap_pi(-float(cur_lo[2])))
            tx, ty, dyaw = float(map_to_ekf[0]), float(map_to_ekf[1]), float(map_to_ekf[2])
            rx, ry = rot2_xy(-dyaw, lo_ned[0] - tx, lo_ned[1] - ty)
            cand_p = np.array([rx, -ry, wrap_pi(-(lo_ned[2] - dyaw))], dtype=float)
            if np.all(np.isfinite(cand_p)):
                prior_use = cand_p
        except (TypeError, ValueError, IndexError):
            pass
    if prior_use is None:
        return None
    try:
        submap_pts = export_fn(pose_now=cur_lo, max_pts=360, voxel_m=0.06)
    except Exception:  # noqa: BLE001
        return None
    if submap_pts is None or len(submap_pts) < 24:
        return None
    try:
        res = reloc_fn(submap_pts, gmap, prior_use, xy_win=float(xy_win), yaw_win_deg=float(yaw_win_deg))
    except Exception:  # noqa: BLE001
        return None
    if res is None or res.get("pose") is None or int(res.get("rank", 0)) < 3:
        return None
    accept_fn = getattr(scan_loc_mod, "accept_partial_overlap", None)
    if accept_fn is not None:
        try:
            ok_po = bool(accept_fn(res, polar=res.get("polar"), min_inl=min_inl))
        except TypeError:
            ok_po = bool(accept_fn(res))
        except Exception:  # noqa: BLE001
            ok_po = False
        if not ok_po:
            return None
    elif float(res.get("inl", 0.0)) < max(float(min_inl), 0.55) or int(res.get("n", 0)) < 24:
        return None
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lidar-map", default=None,
                    help="scan_loc.py GridMap .npz, 'auto' (default: auto-match/build/extend in --map-dir), or 'none' (self-map only)")
    ap.add_argument("--map-dir", default="",
                    help="directory of saved *.npz maps for --lidar-map auto (default: /data if present else dirname(--log))")
    ap.add_argument("--auto-map-max-candidates", type=int, default=5,
                    help="max saved *.npz maps checked in --lidar-map auto (newest first; the largest always included)")
    ap.add_argument("--map-init", type=float, nargs=3, default=None,
                    help="initial map pose x y yaw_deg (default: poses[0] in map or 0 0 0)")
    ap.add_argument("--lidar-mount", type=float, nargs=3, default=[0.0, 0.0, 0.23],
                    help="lidar position in body FLU frame, m")
    ap.add_argument("--lidar-yaw", type=float, default=0.0, help="deg, lidar 0 mark from nose, CCW")
    ap.add_argument("--lidar-min-height", type=float, default=0.35, help="m: ignore scans below this HAGL")
    ap.add_argument("--lidar-min-pts", type=int, default=24)
    ap.add_argument("--lidar-relock-keep-m", type=float, default=0.5,
                    help="a relock this far (m) from the last good fix, and further than the drone can have drifted since, moves the map and not "
                         "the drone; 0 = always the drone")
    ap.add_argument("--lidar-relock-min-pts", type=int, default=None,
                    help="min matched points for lidar init/relock (default max(lidar-min-pts, 26))")
    ap.add_argument("--lidar-rmax", type=float, default=None,
                    help="m, max lidar range for ICP (default: match map's rmax)")
    ap.add_argument("--lidar-min-inl", type=float, default=0.50)
    ap.add_argument("--lidar-max-dyaw", type=float, default=3.0, help="deg, max single-scan lidar yaw slip vs gyro")
    ap.add_argument("--lidar-max-dyaw-rate", type=float, default=4.0, help="deg/s, max lidar yaw slip rate vs gyro")
    ap.add_argument("--search-xy", type=float, default=0.6)
    ap.add_argument("--search-yaw", type=float, default=6.0)
    ap.add_argument("--lidar-window", type=int, default=5,
                    help="adaptive multi-scan super-scan window when raw scan < 36 pts (1 disables)")
    ap.add_argument("--odom-bridge-max-s", type=float, default=45.0,
                    help="s, max duration of LocalSubmapOdom bridging during VIO+map blackouts (0 disables)")
    ap.add_argument("--odom-bridge-max-std", type=float, default=1.10,
                    help="m, max pos_std ceiling during extended LocalSubmapOdom blackout bridging")
    ap.add_argument("--sim-hagl-v118", action="store_true",
                    help="SITL on PX4 v1.17 with EKF2_HGT_REF 2 only: take the height above ground as valid, as v1.18 on the drone says. "
                         "Without it the belly velocity is never used there")
    ap.add_argument("--belly-drift", action="store_true",
                    help="mix the belly camera's speed into the position while VIO is the source (on_belly_drift; not flown)")
    ap.add_argument("--lidar-drift", action="store_true",
                    help="run lidar odometry all the time (gauss_odom.LidarDrift) and let it slowly take the drift out of VIO "
                         "outside the saved map; it also bridges when VIO is gone. Off until flown (2026-12-22)")
    ap.add_argument("--depth-vlidar", action="store_true",
                    help="opt-in: fuse D430 virtual 2D lidar slice when S2 Pro has < 20 raw hits (uses gpu.accel)")
    ap.add_argument("--depth-topic", default="/camera/depth/image_rect_raw",
                    help="D430 uint16 depth image topic for --depth-vlidar")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--no-home-anchor", action="store_true",
                    help="off: lidar home snapshot (home_anchor.py). On by default since flight #12 RTH 3 landed "
                         "~1.2 m off the take-off spot with the EKF 1.2 m off; it gives RTH the EKF error at home "
                         "in .vio_px4.json home_anchor.")
    ap.add_argument("--trail-anchor", action="store_true",
                    help="lidar pictures every metre on the way out, matched on the way back (trail_anchor.py): RTH in a place without "
                         "a map aims at home corrected by them until the home picture matches. Off: not flown yet (2026-12-24).")
    ap.add_argument("--self-map", type=float, default=20.0,
                    help="s: with no --lidar-map, build the lidar map in flight from this much steady hover "
                         "(0 = off, VIO only as before). See SelfMap.")
    ap.add_argument("--self-map-grow", type=float, default=8.0,
                    help="s: add confidently matched scans to the in-flight map and rebuild it this often (0 = never)")
    ap.add_argument("--self-map-max", type=float, default=60.0,
                    help="s: build from what was collected after this long, if >= 60 scans")
    ap.add_argument("--no-self-map-proc", action="store_true",
                    help="run SelfMap builds in a thread instead of a pre-rclpy worker process")
    ap.add_argument("--no-vio", action="store_true")

    ap.add_argument("--rate", type=float, default=10.0, help="Hz, VehicleOdometry publish rate (5-12 Hz)")
    ap.add_argument("--v-nudge", type=float, default=0.08, help="m/s, max slow correction slew rate")
    ap.add_argument("--v-nudge-max", type=float, default=None,
                    help="m/s, max adaptive correction slew rate (default 0.36 when v-nudge >= 0.07, else v-nudge)")
    ap.add_argument("--v-nudge-gain", type=float, default=0.60, help="s^-1, adaptive v_nudge gain on corr_m")
    ap.add_argument("--v-corr-hover", type=float, default=0.010,
                    help="m/s, max corr_xy bleed rate when sticks are centred and hovering (prevents post-stop rubber-band drift)")
    ap.add_argument("--yaw-nudge", type=float, default=8.0, help="deg/s, max yaw correction slew rate")
    ap.add_argument("--max-lead", type=float, default=0.25, help="m, max innovation lead ahead of EKF")
    ap.add_argument("--max-yaw-lead", type=float, default=12.0, help="deg, max yaw lead ahead of EKF")

    ap.add_argument("--pos-std-hover", type=float, default=0.20, help="m, position std in hover-hold lidar")
    ap.add_argument("--pos-std-lidar", type=float, default=0.22, help="m, position std for moving/tilted lidar")
    ap.add_argument("--pos-std-lidar-yaw", type=float, default=0.90,
                    help="m, lidar position std during manual in-place yaw rotation (0 disables)")
    ap.add_argument("--pos-std-vio", type=float, default=0.35, help="m, position std for VIO backup")
    ap.add_argument("--pos-std-r2-vio", type=float, default=0.45,
                    help="m, along-corridor position std for lidar_r2 with fresh VIO")
    ap.add_argument("--pos-std-r2-unconstrained", type=float, default=10.0,
                    help="m, along-corridor position std for lidar_r2 without VIO")
    ap.add_argument("--yaw-std-hover", type=float, default=0.10, help="rad, yaw std in hover-hold lidar")
    ap.add_argument("--yaw-std-lidar", type=float, default=0.10, help="rad, yaw std for moving/tilted lidar")
    ap.add_argument("--yaw-std-vio", type=float, default=0.25, help="rad, yaw std for VIO backup")

    ap.add_argument("--hover-speed", type=float, default=0.10, help="m/s, max EKF speed for hover-hold")
    ap.add_argument("--hover-tilt", type=float, default=10.0, help="deg, max tilt for hover-hold")
    ap.add_argument("--hover-min-pts", type=int, default=28, help="min matched lidar pts for hover-hold")
    ap.add_argument("--hover-min-inl", type=float, default=0.60, help="min lidar inlier fraction for hover-hold")
    ap.add_argument("--stale-s", type=float, default=0.5, help="s, never publish older data")
    ap.add_argument("--lidar-stale-s", type=float, default=1.2,
                    help="s, lidar fixes count as fresh this long (carried forward with the EKF's motion)")
    ap.add_argument("--lidar-drop-grace-s", type=float, default=0.35,
                    help="s, extra EKF-carried lidar grace when active_source is already lidar (prevents bounce re-anchors)")
    ap.add_argument("--holdover-s", type=float, default=2.5,
                    help="s, EKF-propagated continuity during brief VIO/lidar outages without belly_vel (0 disables)")
    ap.add_argument("--holdover-vel-s", type=float, default=9.0,
                    help="s, extended EKF-propagated continuity while belly_vel is actively aiding (prevents xy_reset on brief VIO dips)")

    ap.add_argument("--pose-topic", default="/ov_msckf/poseimu")
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--points-prefix", default="/ov_msckf/points_")
    ap.add_argument("--no-features", action="store_true")
    ap.add_argument("--feat-min", type=int, default=2)
    ap.add_argument("--feat-good", type=int, default=8,
                    help="feature count for q=100 (8: n=5 -> q=50 usable, n=6 -> q=66 >= q_recover, n<=4 -> q<=33 rejected)")
    ap.add_argument("--speed-max", type=float, default=2.5)
    ap.add_argument("--vio-jump", type=float, default=0.25)
    ap.add_argument("--vio-ekf-err", type=float, default=0.35)
    ap.add_argument("--vio-yaw-jump", type=float, default=8.0, help="deg, single-frame VIO yaw jump gate")
    ap.add_argument("--vio-ekf-yaw-err", type=float, default=8.0, help="deg, 1 s sliding VIO-vs-EKF yaw drift gate")
    ap.add_argument("--vio-gyro-yaw-err", type=float, default=3.0, help="deg, 3 s sliding VIO-vs-gyro yaw drift gate")
    ap.add_argument("--q-recover", type=int, default=65)
    ap.add_argument("--q-hold", type=float, default=0.5)
    ap.add_argument("--no-vio-vel", action="store_true",
                    help="disable OpenVINS body-FRD velocity fallback when belly_vel is unavailable")
    ap.add_argument("--vio-vel-std", type=float, default=0.25,
                    help="m/s, base velocity std for OpenVINS fallback EV_vel (belly_vel primary is 0.12 m/s)")
    ap.add_argument("--vio-vel-max-lead", type=float, default=0.55,
                    help="m/s, max |VIO - EKF| velocity lead sent (stays inside PX4 EKF2_EVV_GATE=3 without reset)")
    ap.add_argument("--ekf-phys-err", type=float, default=0.38,
                    help="m/s, 1 s tilt F=ma velocity-change error threshold that flags EKF velocity as flow-poisoned")

    ap.add_argument("--init-topic", default="",
                    help="publish FC state on demand for OpenVINS mid-air restart (e.g. /ov_msckf/init_state)")
    ap.add_argument("--state-file", default="", help="JSON state file (compatible with vio_px4 / flight_console)")
    ap.add_argument("--log", default="", help="directory for CSV log")
    ap.add_argument("--warm-map-backend", action="store_true",
                    help="load the self-map numerical backend before starting ROS callbacks")
    ap.add_argument("--scan-snap-s", type=float, default=-1.0,
                    help="s, opt-in scan snapshot JSONL period (>0 enables pos_scans_*.jsonl; -1 disables)")
    ap.add_argument("--legacy-att-sub", action="store_true",
                    help="subscribe to vehicle_attitude (98 Hz) + vehicle_angular_velocity (245 Hz) instead of vehicle_odometry (98 Hz)")
    ap.add_argument("--sim", action="store_true", help="SITL: use /clock and measure PX4 time offset")
    ap.add_argument("--poll-hz", type=float, default=25.0,
                    help="Hz, drain FC/VIO topics from a timer instead of per-message callbacks (0 = off; not in --sim)")
    ap.add_argument("--belly-port", type=int, default=14670,
                    help="UDP port for belly_flow.py frames (0 = no belly-camera velocity); see belly_vel.py")
    ap.add_argument("--belly-calib", default=os.path.join(HERE, "belly_calib.json"))
    ap.add_argument("--belly-flag", default="/data/.belly_vel",
                    help="file holding 0 turns the belly velocity off live (missing = on)")
    ap.add_argument("--belly-lat", type=float, default=0.06, help="s, frame arrival after exposure")
    ap.add_argument("--belly-gate", type=float, default=0.4, help="m/s, max |belly - EKF| velocity sent")
    ap.add_argument("--belly-ground-gate", type=float, default=1.0,
                    help="m/s, the same gate while landing below 0.35 m (log145: there the EKF drifts, not the camera)")
    ap.add_argument("--online-cal", "--belly-online-cal", dest="online_cal", action="store_true",
                    help="opt-in: enable causal BellyOnlineCalibrator scale+yaw RLS (default OFF)")
    ap.add_argument("--fusion-ekf", action="store_true",
                    help="opt-in: enable 5-state Student-t/Huber FusionEKF + visual reloc correction (default OFF)")
    ap.add_argument("--visual-reloc-udp", type=int, default=0,
                    help="opt-in UDP port receiving JSON visual reloc fixes (0 = disabled, e.g. 14675)")
    ap.add_argument("--fusion-shadow", action="store_true", help="log experimental XY fusion without sending it to PX4")
    a = ap.parse_args()
    if a.fusion_shadow and not a.log:
        ap.error("--fusion-shadow needs --log DIR")

    # Resolve Auto-Map vs manual vs none mode before forking _SelfMapWorker
    cli_lmap = a.lidar_map  # None when omitted (e.g. vio_bench.sh default), else explicit string
    raw_lmap = "auto" if cli_lmap is None else str(cli_lmap).strip()
    if a.no_lidar:
        auto_mode = "none"
        manual_map_path = ""
    elif raw_lmap in ("none", "/data/none", ""):
        auto_mode = "none"
        manual_map_path = ""
    elif raw_lmap in ("auto", "/data/auto"):
        auto_mode = "auto"
        manual_map_path = ""
        # When launched via vio_bench.sh without --lidar-map (cli_lmap is None), respect explicit "none" pick
        # written by bench_ctl.py in /data/.vio_args.json (while explicit --lidar-map auto always forces auto).
        if cli_lmap is None and not a.map_dir and os.path.isfile("/data/.vio_args.json"):
            try:
                with open("/data/.vio_args.json") as _vf:
                    _va = json.load(_vf)
                if str(_va.get("lidar_map") or "").strip().lower() == "none":
                    auto_mode = "none"
            except (OSError, ValueError):
                pass
    else:
        auto_mode = "manual"
        manual_map_path = raw_lmap
    collecting_map = not manual_map_path and not a.no_lidar and a.self_map > 0
    if a.warm_map_backend and not collecting_map:
        ap.error("--warm-map-backend requires self-mapping without a saved lidar map")

    map_dir = str(a.map_dir or "").strip()
    if not map_dir:
        if raw_lmap == "/data/auto" or (a.log and os.path.abspath(a.log).startswith("/data/")):
            map_dir = "/data"
        elif a.log:
            map_dir = os.path.dirname(os.path.abspath(a.log))
        elif os.path.isdir("/data"):
            map_dir = "/data"

    # Fork the low-priority SelfMap/Auto-Map worker process BEFORE importing/initializing rclpy or CycloneDDS
    # so the process is still single-threaded (POSIX-safe) and cv2 is pre-imported off-GIL before arming.
    self_map_worker = None
    if not a.no_lidar and not a.no_self_map_proc and (auto_mode == "auto" or (auto_mode == "none" and a.self_map > 0)):
        try:
            self_map_worker = _SelfMapWorker()
            if self_map_worker.alive():
                print("pos_supervisor: off-GIL map worker ready (nice 10, cv2 pre-warmed)", flush=True)
            else:
                self_map_worker.close()
                self_map_worker = None
        except Exception as e:  # noqa: BLE001
            print("pos_supervisor: map worker fallback to thread (%s)" % e, flush=True)
            self_map_worker = None

    import rclpy
    from rclpy.clock import Clock, ClockType
    try:
        from rclpy.executors import ExternalShutdownException
    except ImportError:
        ExternalShutdownException = ()
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan, PointCloud2
    from px4_msgs.msg import (
        ManualControlSetpoint,
        VehicleAngularVelocity,
        VehicleAttitude,
        VehicleLocalPosition,
        VehicleOdometry,
    )
    import px4_msgs.msg as px4m
    from px4_cdr import (
        AngularVelocityParser,
        AttitudeParser,
        LocalPositionParser,
        ManualControlParser,
        OdometryParser,
        LeanLoop,
        PolledSubs,
    )

    gmap = None
    self_map = None
    auto_map = AutoMap(
        mode=("none" if a.no_lidar else auto_mode),
        map_dir=map_dir,
        manual_path=manual_map_path,
        max_candidates=a.auto_map_max_candidates,
        extend_period_s=max(5.0, float(a.self_map_grow)) if a.self_map_grow > 0 else 1e9,
    )
    if a.no_lidar:
        auto_map.status = "disabled"
        auto_map.info = "lidar disabled"
    map_init = (0.0, 0.0, 0.0)
    r_max_scan = 11.5
    _scan_loc_mod = None
    if not a.no_lidar and (manual_map_path or auto_mode == "auto" or a.self_map > 0 or a.lidar_drift or a.trail_anchor):
        import scan_loc as _scan_loc_mod
        from scan_loc import (
            GridMap,
            LocalSubmapOdom,
            ScanWindowBuffer,
            icp as _icp_fixed_tol,
            level_scan,
            map_rmax,
            merge_virtual_lidar,
            search,
        )

        def icp(m, L, prior, **kw):
            return _range_aware_inliers(m, L, _icp_fixed_tol(m, L, prior, **kw))
    if collecting_map:
        if a.warm_map_backend:
            start = time.monotonic()
            GridMap.ndimage_backend()
            print("pos_supervisor: self-map backend loaded in %.0f ms" % (1000 * (time.monotonic() - start)),
                  flush=True)
        self_map = SelfMap(seconds=a.self_map, max_seconds=max(a.self_map_max, a.self_map), grow_s=a.self_map_grow)
        if auto_mode == "auto":
            print("pos_supervisor: auto-map active (%s; fallback self-map %.0f s)" % (auto_map.info, a.self_map), flush=True)
        else:
            print("pos_supervisor: no lidar map: building one in flight from %.0f s of steady hover (--self-map)"
                  % a.self_map, flush=True)
    if manual_map_path and not a.no_lidar:
        gmap = GridMap.load(manual_map_path)
        r_max_scan = float(a.lidar_rmax) if a.lidar_rmax is not None else map_rmax(gmap)
        if a.map_init is not None:
            map_init = (a.map_init[0], a.map_init[1], math.radians(a.map_init[2]))
        elif "poses" in gmap.extra and len(gmap.extra["poses"]) > 0:
            p0 = gmap.extra["poses"][0]
            map_init = (float(p0[1]), float(p0[2]), float(p0[3]))
        print("pos_supervisor: map %s (%dx%d, %d occ, rmax %.1f m, init %.2f %.2f %.1f deg)" % (
            manual_map_path, gmap.nx, gmap.ny, int(gmap.occ.sum()), r_max_scan,
            map_init[0], map_init[1], math.degrees(map_init[2])), flush=True)

    lidar_enabled = (not a.no_lidar) and (gmap is not None or self_map is not None or auto_mode == "auto" or a.lidar_drift or a.trail_anchor)
    shadow = shadow_log = None
    log_f = None
    lidar_log = None
    scan_log = None
    timing = SupervisorTiming()
    if a.log:
        os.makedirs(a.log, exist_ok=True)
        ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        lpath = os.path.join(a.log, "pos_supervisor_%s.csv" % ts_tag)
        log_f = AsyncLogWriter(lpath, PositionSupervisor.LOG_HEADER)
        if self_map is not None:
            timing.open(os.path.join(a.log, "pos_timing_%s.csv" % ts_tag))
        if a.fusion_shadow:
            from xy_fusion import ShadowXY
            shadow = ShadowXY(a.stale_s, a.lidar_stale_s, a.holdover_s, bridge_odom=a.odom_bridge_max_s)
            shadow_log = AsyncLogWriter(os.path.join(a.log, "xy_shadow_%s.csv" % ts_tag), shadow.HEADER)
        print("pos_supervisor: logging %s (async)" % lpath, flush=True)
        if lidar_enabled:
            lidar_lpath = os.path.join(a.log, "pos_lidar_%s.csv" % ts_tag)
            lidar_log = AsyncLogWriter(lidar_lpath, PositionSupervisor.LIDAR_LOG_HEADER)
            if a.scan_snap_s > 0.0:
                scan_lpath = os.path.join(a.log, "pos_scans_%s.jsonl" % ts_tag)
                scan_log = AsyncLogWriter(scan_lpath, "")
                print("pos_supervisor: scan snapshots %.1fs -> %s" % (a.scan_snap_s, scan_lpath), flush=True)

    sup = PositionSupervisor(
        rate_hz=a.rate,
        v_nudge=a.v_nudge,
        v_nudge_max=a.v_nudge_max,
        v_nudge_gain=a.v_nudge_gain,
        v_corr_hover=a.v_corr_hover,
        yaw_nudge_deg=a.yaw_nudge,
        max_lead=a.max_lead,
        max_yaw_lead_deg=a.max_yaw_lead,
        pos_std_hover=a.pos_std_hover,
        pos_std_lidar=a.pos_std_lidar,
        pos_std_lidar_yaw=a.pos_std_lidar_yaw,
        pos_std_vio=a.pos_std_vio,
        pos_std_r2_vio=a.pos_std_r2_vio,
        pos_std_r2_unconstrained=a.pos_std_r2_unconstrained,
        yaw_std_hover=a.yaw_std_hover,
        yaw_std_lidar=a.yaw_std_lidar,
        yaw_std_vio=a.yaw_std_vio,
        hover_speed=a.hover_speed,
        hover_tilt_deg=a.hover_tilt,
        hover_min_pts=a.hover_min_pts,
        hover_min_inl=a.hover_min_inl,
        lidar_min_pts=a.lidar_min_pts,
        lidar_relock_min_pts=a.lidar_relock_min_pts,
        lidar_relock_keep_m=a.lidar_relock_keep_m,
        lidar_min_inl=a.lidar_min_inl,
        lidar_max_dyaw_deg=a.lidar_max_dyaw,
        lidar_max_dyaw_rate_deg=a.lidar_max_dyaw_rate,
        stale_s=a.stale_s,
        lidar_stale_s=a.lidar_stale_s,
        lidar_drop_grace_s=a.lidar_drop_grace_s,
        holdover_s=a.holdover_s,
        holdover_vel_s=a.holdover_vel_s,
        vio_feat_min=a.feat_min,
        vio_feat_good=a.feat_good,
        vio_speed_max=a.speed_max,
        vio_jump_m=a.vio_jump,
        vio_ekf_err_m=a.vio_ekf_err,
        vio_yaw_jump_deg=a.vio_yaw_jump,
        vio_ekf_yaw_err_deg=a.vio_ekf_yaw_err,
        vio_gyro_yaw_err_deg=a.vio_gyro_yaw_err,
        vio_q_recover=a.q_recover,
        vio_q_hold=a.q_hold,
        vio_vel_fallback=not a.no_vio_vel,
        vio_vel_std=a.vio_vel_std,
        vio_vel_max_lead=a.vio_vel_max_lead,
        ekf_phys_err_thr=a.ekf_phys_err,
        odom_bridge_max_s=a.odom_bridge_max_s,
        odom_bridge_max_std=a.odom_bridge_max_std,
        lidar_window_scans=a.lidar_window,
        use_fusion_ekf=a.fusion_ekf,
        allow_vio=not a.no_vio,
        allow_lidar=lidar_enabled,
        log=log_f,
    )
    sup.belly_drift = a.belly_drift

    rclpy.init()
    node = rclpy.create_node("pos_supervisor", parameter_overrides=[Parameter("use_sim_time", value=a.sim)])
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = node.create_publisher(VehicleOdometry, "/fmu/in/vehicle_visual_odometry", qos)
    poll = PolledSubs(node) if (a.poll_hz > 0 and not a.sim) else None
    # scans: looked for 50 times a second (at most 20 ms late), no executor wake-up per message
    sense = PolledSubs(node, depth=2) if poll is not None else None
    loop = LeanLoop(node) if poll is not None else node

    def subscribe(msg_type, topic, cb, q, raw=False, keep_all=True):
        if poll is not None:
            return poll.subscribe(msg_type, topic, cb, q, raw=raw, keep_all=keep_all)
        return node.create_subscription(msg_type, topic, cb, q, raw=raw)

    def unsubscribe(sub):
        if poll is not None:
            poll.destroy(sub)
        else:
            node.destroy_subscription(sub)

    belly = None
    if a.belly_port and os.path.exists(a.belly_calib):
        from belly_vel import BellyVel
        blog = None
        if a.log:
            blog = os.path.join(a.log, "belly_vel_%s.csv" % time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
        belly = BellyVel(a.belly_calib, flag_path=a.belly_flag, lat_s=a.belly_lat, gate=a.belly_gate,
                         ground_gate=a.belly_ground_gate, log_path=blog, online_cal=a.online_cal)
        print("pos_supervisor: belly-camera velocity from udp %d (%s, flag %s)" % (a.belly_port, a.belly_calib,
                                                                                    a.belly_flag), flush=True)
    elif a.belly_port:
        print("pos_supervisor: no %s -> no belly-camera velocity" % a.belly_calib, flush=True)
    pub_init = node.create_publisher(Odometry, a.init_topic, 10) if a.init_topic else None
    odom_parser = OdometryParser(VehicleOdometry)
    att_parser = AttitudeParser(VehicleAttitude)
    ang_vel_parser = AngularVelocityParser(VehicleAngularVelocity)
    lpos_parser = LocalPositionParser(VehicleLocalPosition)
    rc_parser = ManualControlParser(ManualControlSetpoint)

    lock = threading.Lock()
    newest_scan = {"data": None}
    newest_depth = {"data": None}
    scan_wake = threading.Event()
    st = {
        "off_us": 0.0 if not a.sim else None,
        "off_n": 0,
        "off_max": -1e18,
        "ts_ok": False,
        "att": None,
        "rp": (0.0, 0.0),
        "last_att_w": -1e9,
        "last_rc_w": -1e9,
        "last_vio_rx": -1e9,
        "last_init": -1e9,
        "odom_rx": 0,
        "lpos_first_w": None,
        "legacy_sub": bool(a.legacy_att_sub),
        "start_w": time.monotonic(),
        "pub_n": 0,
        "s_hist": collections.deque(maxlen=400),
        "s_t0": time.monotonic(),
        "lag": [],
        "vio_age": [],
        "icp_ms": [],
    }
    st_gyro = {"prev_tss": None, "dpsi": 0.0, "has_dpsi": False, "last_flush": -1e9,
               "yaw": None, "rate": 0.0, "rst": None}
    fcs = {}
    ta_snap = [None]  # the same for TrailAnchor.status()
    ha_snap = [None]  # (arm epoch, monotonic, t_scan, HomeScanAnchor.status()) from the lidar worker

    def now_s():
        if poll is not None:
            t_src = poll.now()
            if t_src is not None:
                return t_src
        return node.get_clock().now().nanoseconds * 1e-9

    def on_odom(raw):
        # Single ~98 Hz vehicle_odometry subscription replaces vehicle_attitude (98 Hz) +
        # vehicle_angular_velocity (245 Hz) = 343 Hz Python WaitSet wakeups on Jetson Nano.
        if st["legacy_sub"]:
            return
        st["odom_rx"] += 1
        ts, tss, qw, qx, qy, qz, _gx, gy, gz = odom_parser.unpack(raw)
        if not (math.isfinite(qw) and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
            return
        n = now_s()
        if n <= 0.0:
            return
        if a.sim:
            if st["off_n"] < 100:
                st["off_max"] = max(st["off_max"], ts - n * 1e6)
                st["off_n"] += 1
                if st["off_n"] >= 20:
                    st["off_us"] = st["off_max"]
                    st["ts_ok"] = True
        else:
            st["ts_ok"] = abs(ts - n * 1e6) < 2e6
        q_wxyz = (qw, qx, qy, qz)
        st["att"] = (tss, q_wxyz)
        roll, pitch, yaw_q = rpy_from_q_wxyz(*q_wxyz)
        st["rp"] = (roll, pitch)
        if belly is not None:
            with lock:
                belly.on_att(n, q_wxyz)
                belly.on_gyro(n, _gx, gy, gz)

        psi_dot = 0.0
        prev_tss = st_gyro["prev_tss"]
        st_gyro["prev_tss"] = tss
        rst = odom_parser.reset_counter(raw)
        if prev_tss is not None and math.isfinite(gy) and math.isfinite(gz):
            dt_tss = (tss - prev_tss) * 1e-6
            if 0.0 < dt_tss <= GYRO_GAP_MAX_S:
                cos_p = math.cos(pitch)
                if abs(cos_p) < 0.25:
                    cos_p = math.copysign(0.25, cos_p)
                psi_dot = (gy * math.sin(roll) + gz * math.cos(roll)) / cos_p
                if dt_tss <= 0.1 or st_gyro["yaw"] is None:
                    st_gyro["dpsi"] += psi_dot * min(dt_tss, 0.1)
                else:
                    st_gyro["dpsi"] += yaw_over_gap(dt_tss, st_gyro["yaw"], yaw_q, st_gyro["rate"], psi_dot, rst != st_gyro["rst"])
                st_gyro["has_dpsi"] = True
        st_gyro["yaw"], st_gyro["rate"], st_gyro["rst"] = yaw_q, psi_dot, rst

        if n - st_gyro["last_flush"] >= 0.02 or st_gyro["last_flush"] < 0.0:
            dpsi = st_gyro["dpsi"]
            has_dpsi = st_gyro["has_dpsi"]
            st_gyro["dpsi"] = 0.0
            st_gyro["has_dpsi"] = False
            st_gyro["last_flush"] = n
            with lock:
                sup.on_ekf_att(n, q_wxyz)
                if has_dpsi:
                    sup.on_ekf_gyro(n, dpsi, psi_dot)

    def on_att(raw):
        # vehicle_attitude runs ~99 Hz on PX4: raw CDR + 100 Hz decimation avoids Python CPU & lock churn
        w_now = time.monotonic()
        if not (a.sim and st["off_n"] < 100) and w_now - st["last_att_w"] < 0.01:
            return
        st["last_att_w"] = w_now
        ts, tss, qw, qx, qy, qz = att_parser.unpack(raw)
        if not (math.isfinite(qw) and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
            return
        n = now_s()
        if n <= 0.0:
            return
        if a.sim:
            if st["off_n"] < 100:
                st["off_max"] = max(st["off_max"], ts - n * 1e6)
                st["off_n"] += 1
                if st["off_n"] >= 20:
                    st["off_us"] = st["off_max"]
                    st["ts_ok"] = True
        else:
            # Real drone (UXRCE_DDS_SYNCT 1): verify timesync has converged within 2 s of ROS clock
            st["ts_ok"] = abs(ts - n * 1e6) < 2e6
        q_wxyz = (qw, qx, qy, qz)
        st["att"] = (tss, q_wxyz)
        roll, pitch, _ = rpy_from_q_wxyz(*q_wxyz)
        st["rp"] = (roll, pitch)
        with lock:
            sup.on_ekf_att(n, q_wxyz)
            if belly is not None:
                belly.on_att(n, q_wxyz)

    def on_ang_vel(raw):
        _ts, tss, _gx, gy, gz = ang_vel_parser.unpack(raw)
        if not (math.isfinite(_gx) and math.isfinite(gy) and math.isfinite(gz)):
            return
        n = now_s()
        if belly is not None and n > 0.0:
            with lock:
                belly.on_gyro(n, _gx, gy, gz)
        prev_tss = st_gyro["prev_tss"]
        st_gyro["prev_tss"] = tss
        if n <= 0.0 or prev_tss is None:
            return
        dt_tss = (tss - prev_tss) * 1e-6
        if dt_tss <= 0.0 or dt_tss > 0.1:
            return
        roll, pitch = st["rp"]
        cos_p = math.cos(pitch)
        if abs(cos_p) < 0.25:
            cos_p = math.copysign(0.25, cos_p)
        psi_dot = (gy * math.sin(roll) + gz * math.cos(roll)) / cos_p
        st_gyro["dpsi"] += psi_dot * dt_tss
        if n - st_gyro["last_flush"] >= 0.02:
            dpsi = st_gyro["dpsi"]
            st_gyro["dpsi"] = 0.0
            st_gyro["last_flush"] = n
            with lock:
                sup.on_ekf_gyro(n, dpsi, psi_dot)

    floor_hold = FloorHold()

    def on_lpos(raw):
        if st["lpos_first_w"] is None:
            st["lpos_first_w"] = time.monotonic()
        (_ts, tss, xy_valid, z_valid, v_xy_valid, _v_z_valid,
         x, y, z, xy_rst, vx, vy, vz, vxy_rst, hdg_rst,
         dist_bottom_valid, dist_bottom) = lpos_parser.unpack(raw)
        if a.sim_hagl_v118 and z_valid and math.isfinite(dist_bottom):
            dist_bottom_valid = True
        fcs["rng"] = {"_t": time.time(), "_m": time.monotonic(),
                      "dist_bottom": round(float(dist_bottom), 3) if math.isfinite(float(dist_bottom)) else None,
                      "dist_bottom_valid": dist_bottom_valid, "z_valid": z_valid,
                      "xy_valid": xy_valid, "v_xy_valid": v_xy_valid}
        n = now_s()
        if n <= 0.0:
            return
        with lock:
            if belly is not None:
                h_b, h_b_ok = floor_hold(n, z, vz, dist_bottom, dist_bottom_valid)
                if floor_hold.held and not st.get("floor_held"):
                    print("pos_supervisor: rangefinder lost, belly velocity goes on with the last floor level", flush=True)
                st["floor_held"] = floor_hold.held
                belly.on_lpos(n, vx, vy, vz, h_b, h_b_ok)
            if shadow is not None:
                if xy_valid and st["ts_ok"] and st["off_us"] is not None:
                    shadow.position(n, (tss - st["off_us"]) * 1e-6, x, y, (xy_rst, hdg_rst))
                else:
                    shadow.reset()
            sup.on_ekf_lpos(
                n, x, y, z, vx, vy, vz,
                hagl=dist_bottom, hagl_valid=dist_bottom_valid, xy_valid=xy_valid,
                xy_rst=xy_rst, vxy_rst=vxy_rst, hdg_rst=hdg_rst,
            )
        # On-demand OpenVINS mid-air init_state publisher
        if (pub_init is not None and st["att"] is not None and st["ts_ok"] and st["off_us"] is not None
                and xy_valid and v_xy_valid and n - st["last_vio_rx"] > 0.3 and n - st["last_init"] >= 0.05):
            qw, qx, qy, qz = st["att"][1]
            o = Odometry()
            t = max(0.0, (tss - st["off_us"]) * 1e-6)
            o.header.stamp.sec = int(t)
            o.header.stamp.nanosec = int((t - int(t)) * 1e9)
            o.header.frame_id = "global"
            o.child_frame_id = "imu"
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = float(x), float(-y), float(-z)
            o.pose.pose.orientation.x, o.pose.pose.orientation.y = float(qx), float(-qy)
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = float(-qz), float(qw)
            o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = float(vx), float(-vy), float(-vz)
            pub_init.publish(o)
            st["last_init"] = n

    def on_rc(raw):
        w_now = time.monotonic()
        if w_now - st["last_rc_w"] < 0.1:
            return
        st["last_rc_w"] = w_now
        _ts, valid, src, roll, pitch, yaw, throttle, a1, a2, a3, a4, a5, a6 = rc_parser.unpack(raw)
        def _rf(v):
            vf = float(v)
            return round(vf, 3) if math.isfinite(vf) else None
        fcs["rc"] = {"_t": time.time(), "_m": w_now, "valid": valid, "data_source": src,
                     "roll": _rf(roll), "pitch": _rf(pitch),
                     "yaw": _rf(yaw), "throttle": _rf(throttle),
                     "aux1": _rf(a1), "aux2": _rf(a2),
                     "aux3": _rf(a3), "aux4": _rf(a4),
                     "aux5": _rf(a5), "aux6": _rf(a6)}
        if not valid:
            return
        n = now_s()
        with lock:
            sup.on_rc(n, roll, pitch, yaw, throttle)

    def emit_out(out, n, bv=None):
        msg = VehicleOdometry()
        msg.timestamp = max(0, int(n * 1e6 + st["off_us"]))
        msg.timestamp_sample = max(0, min(msg.timestamp, int(out["stamp"] * 1e6 + st["off_us"])))
        msg.pose_frame = VehicleOdometry.POSE_FRAME_NED
        msg.position = [float(v) for v in out["pos"]]
        msg.q = [float(v) for v in out["q"]]
        # VELOCITY_FRAME_BODY_FRD required so PX4 ev_control.cpp does not early-return; values stay NaN
        msg.velocity_frame = VehicleOdometry.VELOCITY_FRAME_BODY_FRD
        # belly-camera velocity (belly_vel.py) rides along when valid; NaN otherwise, which PX4 treats as "no
        # velocity" (EKF2_EV_CTRL needs bit 2 = 4 for it to be fused at all)
        msg.velocity = [float(v) for v in bv[0]] if bv is not None else [NAN, NAN, NAN]
        msg.angular_velocity = [NAN, NAN, NAN]
        msg.position_variance = [float(v) for v in out["pos_var"]]
        msg.orientation_variance = [float(v) for v in out["ori_var"]]
        msg.velocity_variance = [float(v) for v in bv[1]] if bv is not None else [NAN, NAN, NAN]
        msg.reset_counter = 0
        msg.quality = int(out["quality"])
        pub.publish(msg)
        if out.get("belly_only"):
            # A temporary velocity block can suppress even the velocity-only fallback.
            timing.mark("velocity_only" if bv is not None else "empty_ev", n)
        else:
            timing.mark("published", n)
        lag = max(0.0, n - out["stamp"])
        va = out.get("vio_age")
        w_m = time.monotonic()
        with lock:
            st["pub_n"] += 1
            st["lag"].append(lag)
            if va is not None:
                st["vio_age"].append(va)
            st["s_hist"].append((w_m, lag))

    def on_vio(m):
        n = now_s()
        st["last_vio_rx"] = n
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p, o = m.pose.pose.position, m.pose.pose.orientation
        with lock:
            sup.on_vio_pose(stamp, (p.x, p.y, p.z), (o.x, o.y, o.z, o.w), list(m.pose.covariance), n)
            if shadow is not None:
                shadow.on_vio(n, stamp, sup)

    def on_scan(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        st = float(getattr(m, "scan_time", 0.0))
        with lock:
            newest_scan["data"] = (t, np.array(m.ranges, float), float(m.angle_min), float(m.angle_increment), st)
        scan_wake.set()

    mapst = {"gmap": gmap, "rmax": r_max_scan, "self_map_active": (self_map is not None)}

    def _prewarm_map_search(g):
        # Pre-build thick-wall tables and uint8 BnB pyramid on the background thread
        # so the first airborne init_wait / wide search never stalls EV publication.
        if getattr(g, "_thick_tables", None) is None:
            _thick_wall_tables_of(g)
        try:
            if _scan_loc_mod is not None and hasattr(_scan_loc_mod, "bnb_pyramid_u8"):
                _scan_loc_mod.bnb_pyramid_u8(g, sigma=0.20, max_depth=4)
        except Exception:  # noqa: BLE001
            pass

    def match_auto_map(pending=False):
        try:
            if pending:
                matched, g, _res = auto_map.adopt_pending()
            else:
                matched, g, _res = auto_map.run_match(worker=self_map_worker)
            if matched and g is not None:
                _prewarm_map_search(g)
                with lock:
                    mapst["gmap"] = g
                    mapst["rmax"] = float(a.lidar_rmax) if a.lidar_rmax is not None else auto_map._rmax
                    mapst["self_map_active"] = False
                    mapst["own_map"] = None
            print("pos_supervisor: auto-map %s: %s" % (auto_map.status, auto_map.info), flush=True)
        finally:
            auto_map.searching_bg = False

    def check_auto_map():
        def cur_pose(ekf_flu):
            with lock:
                if sup.map_to_ekf is None:
                    return None
                x, y, yaw = ekf_flu[0], -ekf_flu[1], -ekf_flu[2]
                if sup.lidar_last_good_err is not None and not sup.lidar_lost:
                    e = sup.lidar_last_good_err
                    x, y, yaw = x + e[1], y + e[2], wrap_pi(yaw + e[3])
                return sup._ned_pose_to_map((x, y, yaw))
        try:
            if auto_map.upgrade_turn():
                old = auto_map.active_map
                matched, g, r = auto_map.run_upgrade(worker=self_map_worker)
                if matched:
                    _prewarm_map_search(g)
                    with lock:
                        sup.drop_map_lock()
                        mapst["gmap"] = g
                        mapst["rmax"] = float(a.lidar_rmax) if a.lidar_rmax is not None else auto_map._rmax
                        mapst["own_map"] = None
                    print("pos_supervisor: auto-map changed from %s to the fuller %s (score %.2f, margin %.2f)" % (
                        old, auto_map.active_map, r["sota_score"], r["margin"]), flush=True)
                return
            was_new = auto_map.lock_pending
            res, r = auto_map.run_check(cur_pose, worker=self_map_worker)
            if res == "moved" and was_new:
                with lock:
                    sup.drop_map_lock()
                    auto_map.map_to_ekf_hint = (tuple(r["pose0"]), tuple(r["ekf0"]))
                    auto_map._start_lock(r)
                print("pos_supervisor: auto-map lock was wrong, moved to %.2f %.2f m %.0f deg (score %.2f, margin %.2f)" % (
                    r["pose_now"][0], r["pose_now"][1], math.degrees(r["pose_now"][2]), r["sota_score"], r["margin"]),
                    flush=True)
            elif res == "moved":
                with lock:
                    # the search took seconds on the Nano: move the pose on with the EKF to now
                    t_n = now_s()
                    ek_n = sup.ekf_at(t_n)
                    if ek_n is not None:
                        T = _se2_mul(tuple(r["pose0"]), _se2_inv(tuple(r["ekf0"])))
                        r["pose_now"] = _se2_mul(T, (ek_n[0], -ek_n[1], -ek_n[8]))
                    rl = "no_ekf" if ek_n is None else sup.relock_verified(
                        t_n, r["pose_now"], r["match_score"], r["n_pts"])
                print("pos_supervisor: auto-map check: position was off, relock %s at %.2f %.2f m (score %.2f, margin %.2f)"
                      % (rl, r["pose_now"][0], r["pose_now"][1], r["sota_score"], r["margin"]), flush=True)
            elif res == "same" and was_new and not auto_map.lock_pending:
                print("pos_supervisor: auto-map lock confirmed (score %.2f, margin %.2f)" % (
                    r["sota_score"], r["margin"]), flush=True)
        except Exception as e:  # noqa: BLE001
            print("pos_supervisor: auto-map check error: %r" % e, flush=True)
        finally:
            auto_map.searching_bg = False

    def extend_auto_map(t, g_cur):
        try:
            ok_e, g_new, msg_e = auto_map.run_extend(t, g_cur, worker=self_map_worker)
            if ok_e and g_new is not None:
                _prewarm_map_search(g_new)
                with lock:
                    if mapst["gmap"] is g_cur:
                        mapst["gmap"] = g_new
                    else:                       # another map took over meanwhile: keep that one
                        msg_e += ", not used: the map was changed"
            print("pos_supervisor: auto-map extend: %s" % msg_e, flush=True)
        finally:
            auto_map.updating_bg = False

    def build_self_map():
        if auto_map.mode == "auto":
            save_path = auto_map.new_save_path(a.log)
            auto_map.status = "building"
        else:
            save_path = (os.path.join(a.log, "selfmap_%s.npz" % time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
                         if a.log else None)
        timing.mark("map_start")
        arm_ep = (fcs.get("status") or {}).get("_arm_epoch")
        g = None
        try:
            g = self_map.build(worker=self_map_worker, save_path=save_path)
        finally:
            timing.mark("map_built" if g is not None else "map_failed")
        if g is not None:
            if save_path is not None:
                timing.mark("map_saved" if "saved " in self_map.info else "map_save_failed")
            if getattr(g, "_thick_tables", None) is None:
                _thick_wall_tables_of(g)
            timing.mark("map_indexed")
            with lock:
                if auto_map.mode == "auto":
                    auto_map.on_self_map_built(save_path, g)
                    mapst["self_map_active"] = False
                mapst["gmap"] = g
                mapst["own_map"] = (arm_ep,)
            timing.mark("map_installed")
        print("pos_supervisor: self map %s: %s" % (self_map.state, self_map.info), flush=True)

    def rebuild_self_map(t):
        try:
            g = self_map.rebuild(t, worker=self_map_worker)
            if g is not None:
                if getattr(g, "_thick_tables", None) is None:
                    _thick_wall_tables_of(g)
                with lock:
                    mapst["gmap"] = g
        finally:
            mapst["rebuilding"] = False

    def map_search_again():
        """After a restart of the FC. Called by the lidar thread, which also starts every map job, and only acts while none runs."""
        with lock:
            if sup.new_ekf == 1 and not sup.armed:
                sup.new_ekf = 2
            if (sup.new_ekf != 2 or auto_map.searching_bg or auto_map.updating_bg or mapst.get("rebuilding")
                    or (self_map is not None and self_map.state == "building")):
                return
            sup.new_ekf = 0
            sup.drop_map_lock()
            if auto_map.mode == "manual":       # a map picked by hand stays and locks from its start pose, as after a start
                return
            auto_map.search_again()
            if self_map is not None:
                self_map.restart()
            mapst.update(gmap=None, rmax=r_max_scan, self_map_active=(self_map is not None), own_map=None)
        print("pos_supervisor: auto-map %s: %s" % (auto_map.status, auto_map.info), flush=True)

    def lidar_worker():
        yaw_off = math.radians(a.lidar_yaw)
        rmin_scan = 0.15 if a.sim else 0.35
        home_anchor = None
        if not a.no_home_anchor:
            try:
                from home_anchor import HomeScanAnchor
                home_anchor = HomeScanAnchor()
            except Exception as e:  # noqa: BLE001 - never stop the lidar thread for the RTH helper
                print("pos_supervisor: home anchor off (%s)" % e, flush=True)
        ha_err_n = [0]
        ha_epoch = None
        ha_file = os.path.join(os.path.dirname(a.state_file), ".home_picture.npz") if a.state_file else None
        ha_file_epoch = ha_look_epoch = None    # the arming whose picture was saved / looked for after a start with the FC armed
        ground_epoch = air_epoch = None     # the arming this program saw begin (or found on the ground) / joined in the air
        trail_anchor = None
        if a.trail_anchor:
            try:
                from trail_anchor import TrailAnchor
                trail_anchor = TrailAnchor()
                print("pos_supervisor: trail anchor on (lidar pictures on the way out)", flush=True)
            except Exception as e:  # noqa: BLE001 - never stop the lidar thread for the RTH helper
                print("pos_supervisor: trail anchor off (%s)" % e, flush=True)

        def scan_frame(t_scan):
            """(arming, EKF frame) of a scan, None while an EKF reset is under way."""
            with lock:
                n = sup.frame_at(t_scan)
            return None if n is None else ((fcs.get("status") or {}).get("_arm_epoch"), n)

        def update_home_anchor(t_scan, points, ek):
            nonlocal ha_epoch, ground_epoch, air_epoch, ha_file_epoch, ha_look_epoch
            status = fcs.get("status")
            now_m = time.monotonic()
            # Started (again) in the air: this is not the take-off spot, so no home picture from here (the saved one of this flight comes
            # back), no pictures of a way out that began elsewhere, and no take-off rule for one-flight maps. offboard_exec.py
            # join_flight() does the same for home. SITL 2026-12-24, killed on the way out: landed 0.64-0.74 m off without the picture.
            if (status and status.get("_joined") and ha_look_epoch != status["_arm_epoch"] and home_anchor is not None and ha_file
                    and len(points)):
                ha_look_epoch = status["_arm_epoch"]
                if home_anchor.load(ha_file, status.get("armed_time")):     # it has flown: a low height now is a box or another place
                    ha_epoch = air_epoch = status["_arm_epoch"]
                    print("pos_supervisor: started in flight: picture of the take-off spot taken back", flush=True)
            if status and (not status.get("_joined") or (math.isfinite(ek[9]) and ek[9] < 0.45 and air_epoch != status["_arm_epoch"])):
                ground_epoch = status["_arm_epoch"]
            elif status and math.isfinite(ek[9]) and ground_epoch != status["_arm_epoch"]:
                air_epoch = status["_arm_epoch"]        # a landing later on is not the take-off spot either
            auto_map.start_known = not status or ground_epoch == status["_arm_epoch"]
            if not auto_map.start_known:
                if home_anchor is None or home_anchor.grid is None or air_epoch is None or ha_epoch != air_epoch:
                    return
            if ((home_anchor is None and trail_anchor is None) or not len(points) or not status or status.get("arming_state") != 2
                    or now_m - status["_m"] >= 2.0):
                return
            try:
                epoch = status["_arm_epoch"]
                if epoch != ha_epoch:
                    if home_anchor is not None:
                        home_anchor.reset()
                    if trail_anchor is not None:
                        trail_anchor.reset()
                    ha_epoch = epoch
                if home_anchor is not None:
                    home_anchor.on_scan(t_scan, points, (ek[0], ek[1]), ek[8], ek[9], math.hypot(ek[3], ek[4]), True)
                    ha_snap[0] = (epoch, time.monotonic(), t_scan, home_anchor.status())
                    if ha_file and home_anchor.grid is not None and ha_file_epoch != epoch and auto_map.start_known:
                        ha_file_epoch = epoch
                        home_anchor.save(ha_file, status.get("armed_time"))
                frame = scan_frame(t_scan)
                if trail_anchor is not None and frame is not None and auto_map.start_known:
                    trail_anchor.on_scan(t_scan, points, (ek[0], ek[1]), ek[8], ek[9], True, frame=frame)
                    ta_snap[0] = (epoch, time.monotonic(), t_scan, trail_anchor.status(t_scan))
            except Exception as e:  # noqa: BLE001 - keep the lidar worker running
                ha_err_n[0] += 1
                if ha_err_n[0] in (1, 100, 1000):
                    print("pos_supervisor: home anchor error %d: %s" % (ha_err_n[0], e), flush=True)

        last_snap_t = -1e18
        last_err_snap = {}
        last_search_w = -1e18
        last_wide_w = -1e18
        last_submap_relock_w = -1e18
        consec_empty = 0
        win_buf = ScanWindowBuffer(max_scans=max(1, int(a.lidar_window)))
        local_odom = LocalSubmapOdom(win_scans=max(1, int(a.lidar_window))) if a.odom_bridge_max_s > 0.0 else None
        drift = None
        if a.lidar_drift:
            from gauss_odom import LidarDrift
            drift = LidarDrift()

        def drift_step(t_s, L_s, ek_s, epoch_s):
            """Lidar odometry for one scan; takes the drift out of VIO. Returns its pose (EKF frame, FLU) or None."""
            with lock:
                gy_s, spd_s = sup.gyro_yaw_at(t_s), sup.odom_speeds(t_s)
            p_s = drift.step(t_s, L_s, (ek_s[0], -ek_s[1], -ek_s[8]), -(ek_s[8] if gy_s is None else gy_s),
                             [(vx, -vy, sv) for vx, vy, sv in spd_s], epoch=epoch_s)
            with lock:
                vs_s = sup.vio_state
                if vs_s is not None and vs_s.get("usable") and abs(t_s - vs_s["stamp"]) <= 0.5:
                    drift.mark_good()
                if p_s is not None:
                    st_s = sup.on_lidar_drift(t_s, p_s[0], -p_s[1])
                else:
                    st_s = drift.why
                sup.drift_stat[st_s] = sup.drift_stat.get(st_s, 0) + 1
            return p_s

        depth_acc = None
        depth_dec = {"raw": None, "out": (NAN, None)}

        def depth_u16_of(raw):
            """Serialized Image -> (stamp, uint16 picture or None). Decoded once per picture, here and not on arrival."""
            if raw is not depth_dec["raw"]:
                out = (NAN, None)
                try:
                    t_d, h_d, w_d, enc, px = parse_image(raw)
                    if enc in ("16UC1", "mono16") and h_d > 0 and w_d > 0:
                        out = (t_d, px.view(np.uint16)[:h_d * w_d].reshape(h_d, w_d))
                except (ValueError, IndexError, TypeError, struct.error):
                    pass
                depth_dec["raw"], depth_dec["out"] = raw, out
            return depth_dec["out"]

        if a.depth_vlidar:
            try:
                from gpu import accel as _dacc
                from depth_obstacle import parse_image
                if hasattr(_dacc, "depth_virtual_lidar"):
                    depth_acc = _dacc
            except Exception:  # noqa: BLE001
                depth_acc = None
        # Relock hint (2026-12-12, log147/148): a relock needs two consistent candidates < 1.5 s apart, but the wide
        # search that finds a far-off one runs at most every 1.5 s, so its candidates never paired (flights 2-3:
        # 0.83-0.95 inlier candidates 1.5-3.3 s apart, all dropped). The scan after a "relock_wait" is also matched
        # from that candidate's pose moved on by the EKF since then.
        relock_hint = None
        while rclpy.ok():
            if not scan_wake.wait(0.5):
                continue
            scan_wake.clear()
            with lock:
                sc, newest_scan["data"] = newest_scan["data"], None
            if sc is None:
                continue
            if sup.new_ekf:
                map_search_again()
            t_start, ranges, angle_min, angle_inc, scan_time = sc
            deskew_dt = float(scan_time) if (not a.sim and math.isfinite(scan_time) and 0.03 < scan_time < 0.50) else 0.0
            t_scan = t_start + 0.5 * deskew_dt
            with lock:
                gmap = mapst["gmap"]
                r_max_cur = mapst["rmax"]
                sm_active = mapst.get("self_map_active", False)
            if gmap is None:
                # Auto-Map search & parallel SelfMap collection (zero wasted time if no saved map matches)
                with lock:
                    ek = sup.ekf_at(t_scan)
                    wz_scan = sup.scan_yaw_rate_ned(t_start, deskew_dt) if deskew_dt > 0.0 else 0.0
                if ek is None or ek[9] < a.lidar_min_height:
                    continue
                L, beam_a = level_scan(ranges, angle_min + yaw_off, angle_inc, ek[6], -ek[7], a.lidar_mount,
                                       rmin=rmin_scan, rmax=r_max_cur, height=ek[9])
                if deskew_dt > 0.0 and len(L):
                    L = deskew_scan_yaw(L, beam_a, wz_scan, deskew_dt, yaw_off=yaw_off, ref_frac=0.5)
                update_home_anchor(t_scan, L, ek)
                if drift is not None:
                    with lock:
                        epoch_n = (sup.ekf_rst_counts["xy"], sup.ekf_rst_counts["hdg"])
                    p_dr = drift_step(t_scan, L, ek, epoch_n)
                    if p_dr is not None and drift.age() > 0.5:  # no map and VIO gone: the lidar carries the position
                        b = drift.bridge_fix(p_dr)
                        with lock:
                            sup.on_lidar_odom(t_scan, b["pose"][0], -b["pose"][1], -b["pose"][2], b["sigma_xy"], b["inl"], b["n"], 3,
                                              b["age_s"], b["dist_m"], now=now_s(), max_s=b["max_s"], max_dist=b["max_dist"])
                frame = scan_frame(t_scan)
                if auto_map.mode == "auto" and auto_map.status == "searching":
                    if frame is not None:
                        auto_map.add_probe(t_scan, L, ek, frame)
                    if auto_map.pending_due(t_scan):
                        auto_map.searching_bg = True
                        threading.Thread(target=match_auto_map, kwargs={"pending": True}, daemon=True).start()
                    elif auto_map.probe_ready(t_scan):
                        auto_map.searching_bg = True
                        threading.Thread(target=match_auto_map, daemon=True).start()
                if self_map is not None and sm_active and self_map.state == "collecting" and sup.armed and frame is not None:
                    self_map.add(t_scan, L, ek, frame)
                    if (self_map.ready(t_scan) and not auto_map.searching_bg
                            and not auto_map.hold_self_map(t_scan)):
                        self_map.state = "building"
                        if auto_map.mode == "auto":
                            auto_map.status = "building"
                        timing.mark("map_request", t_scan)
                        threading.Thread(target=build_self_map, daemon=True).start()
                continue
            with lock:
                init = map_init
                ek0 = sup.ekf_at(t_scan)
                if auto_map.map_to_ekf_hint is not None and ek0 is not None:
                    h_init = auto_map.prior_from_hint(ek0)
                    if h_init is not None:
                        init = h_init
                elif self_map is not None and sm_active and ek0 is not None:
                    # map drawn in the EKF frame: the matching prior is the EKF pose itself
                    init = (ek0[0], -ek0[1], -ek0[8])
                prior, need_search, ek = sup.map_prior_from_ekf(t_scan, default_init=init)
                raw_ekf_map = sup.raw_ekf_map_pose(ek)
                prior_full = sup.map_prior_full(t_scan)
                has_map = (sup.map_to_ekf is not None)
                relock_min_pts = sup.lidar_relock_min_pts
                relock_min_inl = sup.lidar_relock_min_inl
                wz_scan = sup.scan_yaw_rate_ned(t_start, deskew_dt) if deskew_dt > 0.0 else 0.0
                ekf_epoch = (sup.ekf_rst_counts["xy"], sup.ekf_rst_counts["hdg"])
                lo_epoch = (sup.lo_void_n, sup.ekf_rst_counts["hdg"])
                before_rst = sup.last_xy_rst_t is not None and t_scan < sup.last_xy_rst_t
                depth_snap = newest_depth["data"] if depth_acc is not None else None
            if ek is None or prior is None:
                continue
            hagl = ek[9]
            if hagl < a.lidar_min_height:
                continue
            c0 = time.time()
            w_now = time.monotonic()
            # FRD roll/pitch -> FLU levelling: roll same sign, pitch negated
            L_raw, beam_a = level_scan(ranges, angle_min + yaw_off, angle_inc, ek[6], -ek[7], a.lidar_mount,
                                       rmin=rmin_scan, rmax=r_max_cur, height=hagl)
            if deskew_dt > 0.0 and len(L_raw):
                L_raw = deskew_scan_yaw(L_raw, beam_a, wz_scan, deskew_dt, yaw_off=yaw_off, ref_frac=0.5)
            update_home_anchor(t_scan, L_raw, ek)
            n_raw = len(L_raw)
            L_aug = L_raw
            if depth_acc is not None and n_raw < 20 and depth_snap is not None:
                t_d, d_u16 = depth_u16_of(depth_snap)
                if d_u16 is not None and abs(t_scan - t_d) <= 0.35:
                    try:
                        # depth_virtual_lidar uses PX4 FRD roll/pitch directly and returns yaw-only body FLU
                        pts_v, _, _ = depth_acc.depth_virtual_lidar(
                            d_u16, roll=ek[6], pitch=ek[7], hagl=hagl, lidar_z=float(a.lidar_mount[2]),
                            step=max(1, d_u16.shape[1] // 160),      # the same 160 x 120 pixels from either topic
                        )
                        L_aug, _ = merge_virtual_lidar(L_raw, pts_v)
                    except Exception:  # noqa: BLE001
                        L_aug = L_raw
            odom_flu = (ek[0], -ek[1], -ek[8])
            p_dr = drift_step(t_scan, L_raw, ek, ekf_epoch) if drift is not None else None
            L, _wmeta = win_buf.push_and_build(t_scan, L_aug, odom_flu, epoch=ekf_epoch)
            n_sup = len(L)
            with lock:
                sup.lidar_n_raw = int(n_raw)
                sup.lidar_superscan_n = int(n_sup)
            prior_ekf = prior.copy()
            prior_icp = prior.copy()
            did_search = 0
            escape_to_raw = False
            if n_sup < 16:
                dt_ms = (time.time() - c0) * 1e3
                with lock:
                    status = sup.on_lidar_fix(t_scan, None, 0, 0.0, n_sup, now=now_s())
                    m2e = sup.map_to_ekf
                if lidar_log is not None:
                    tx, ty, tdy = m2e if m2e is not None else (NAN, NAN, NAN)
                    lidar_log.write(
                        "%.3f,%s,0,%d,0,0.00,nan,nan,nan,nan,nan,nan,nan,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,nan,nan,%.2f,0\n"
                        % (t_scan, status, n_raw, prior_ekf[0], prior_ekf[1], prior_ekf[2],
                           prior_icp[0], prior_icp[1], prior_icp[2], tx, ty, tdy, dt_ms)
                    )
                continue
            if not has_map:
                # Try fast local ICP first (~1 ms): if already right on map_init (inl >= 0.90),
                # confirm in 2 consecutive scans (~0.2 s) without delaying takeoff EV lock.
                # Otherwise (taking off 0.5-2.0 m / 5-25 deg away from mapping start as in log86),
                # run wide acquisition so narrow 0.6 m search never locks a false local minimum.
                fix = icp(gmap, L, prior_ekf)
                if not (fix is not None and fix["rank"] == 3 and fix["inl"] >= 0.90 and fix["n"] >= relock_min_pts):
                    if (w_now - last_search_w) < 0.20:
                        continue
                    last_search_w = w_now
                    init_xy = max(a.search_xy, 2.0)
                    init_yaw = max(a.search_yaw, 25.0)
                    prior_i, _ = search(gmap, L, prior_ekf, xy=init_xy, yaw_deg=init_yaw)
                    fix_i = icp(gmap, L, prior_i)
                    did_search = 2
                    if fix_i is not None and (fix is None or (fix_i["rank"], fix_i["inl"]) > (fix["rank"], fix["inl"])):
                        fix = fix_i
                        prior_icp = prior_i
            else:
                # Always try fast local ICP from EKF prior first (~1-2 ms laptop, ~6-12 ms Nano):
                # locked 6 Hz tracking uses annealed Geman-McClure (k=0.085 m) for -78.6% bystander pull
                # and -14% CPU; wide relock / need_search keeps Cauchy's wider capture basin.
                fix = icp(gmap, L, prior_ekf, kernel=("cauchy" if need_search else "gm"))
                # On sparse / prior-drift misses, optionally try Worker 2A multi-hypothesis ICP + partial-overlap gate
                fix = _try_multihyp_icp(_scan_loc_mod, gmap, L, prior_ekf, fix,
                                        min_inl=a.lidar_min_inl, min_pts=a.lidar_min_pts,
                                        need_search=need_search)
                # Dual-prior escape check (log27 bystander/corridor slide): if lidar_last_good_err pulled
                # prior_ekf > 0.35 m away from raw EKF, test one cheap (~1 ms) local ICP from raw_ekf_map.
                # If raw_ekf_map locks strongly onto static walls with significantly higher inliers, escape!
                escape_to_raw = False
                if (raw_ekf_map is not None
                        and math.hypot(prior_ekf[0] - raw_ekf_map[0], prior_ekf[1] - raw_ekf_map[1]) > 0.35):
                    fix_raw = icp(gmap, L, raw_ekf_map)
                    if (fix_raw is not None and fix_raw["rank"] == 3 and fix_raw["n"] >= relock_min_pts
                            and fix_raw["inl"] >= max(0.75, (fix["inl"] if fix is not None else 0.0) + 0.12)
                            and math.hypot(fix_raw["pose"][0] - raw_ekf_map[0],
                                           fix_raw["pose"][1] - raw_ekf_map[1]) <= 0.30):
                        fix = fix_raw
                        prior_icp = raw_ekf_map
                        escape_to_raw = True
                if prior_full is not None and not escape_to_raw:
                    fix_f = icp(gmap, L, prior_full)
                    if (fix_f is not None and fix_f["rank"] == 3 and fix_f["n"] >= a.lidar_min_pts and fix_f["inl"] >= a.lidar_min_inl
                            and (fix is None or fix["rank"] < 3 or fix_f["inl"] > fix["inl"])):
                        fix = fix_f
                        prior_icp = prior_full
                        did_search = 4
                if relock_hint is not None and w_now - relock_hint[2] < 1.2:
                    hp = relock_hint[0] + (np.asarray(prior_ekf, dtype=float) - relock_hint[1])
                    hp[2] = wrap_pi(hp[2])
                    fix_h = icp(gmap, L, hp)
                    if fix_h is not None and (fix is None or (fix_h["rank"], fix_h["inl"]) > (fix["rank"], fix["inl"])):
                        fix = fix_h
                        prior_icp = hp
                        did_search = 3
                local_relock_ok = (
                    fix is not None and fix["rank"] == 3
                    and fix["inl"] >= max(0.80, relock_min_inl)
                    and fix["n"] >= relock_min_pts
                )
                local_usable = (
                    fix is not None
                    and fix.get("rank", 0) >= 2
                    and fix.get("inl", 0.0) >= a.lidar_min_inl
                    and fix.get("n", 0) >= min(a.lidar_min_pts, 16)
                )
                if not local_usable:
                    consec_empty += 1
                else:
                    consec_empty = 0
                want_search = _should_lidar_search(need_search, fix, local_relock_ok, a.lidar_min_inl, a.lidar_min_pts)
                if need_search and consec_empty >= 12:
                    srch_period, wide_period = 1.50, 4.00
                elif need_search and consec_empty >= 4:
                    srch_period, wide_period = 1.00, 3.00
                else:
                    srch_period, wide_period = 0.40, 1.50
                if (want_search and (w_now - last_search_w) >= srch_period
                        and _scan_overlaps_map_bbox(gmap, L, prior_ekf, a.search_xy, a.search_yaw)):
                    last_search_w = w_now
                    prior_s, _ = search(gmap, L, prior_ekf, xy=a.search_xy, yaw_deg=a.search_yaw)
                    fix_s = icp(gmap, L, prior_s)
                    did_search = 1
                    if _accept_search_fix(need_search, fix, fix_s, prior_ekf, a.lidar_min_inl, a.lidar_min_pts):
                        fix = fix_s
                        prior_icp = prior_s
                        if (fix.get("rank", 0) >= 2 and fix.get("inl", 0.0) >= a.lidar_min_inl
                                and fix.get("n", 0) >= min(a.lidar_min_pts, 16)):
                            consec_empty = 0
                if (need_search and n_sup >= relock_min_pts
                        and (fix is None or fix["rank"] < 3
                             or fix["inl"] < max(a.lidar_min_inl, relock_min_inl)
                             or fix["n"] < relock_min_pts)
                        and (w_now - last_wide_w) >= wide_period):
                    wide_xy = max(a.search_xy, 1.5)  # 2.5 m after an outage was tried 2026-12-22: wrong relocks on flight #12
                    wide_yaw = max(a.search_yaw, 15.0)
                    if ((wide_xy > a.search_xy or wide_yaw > a.search_yaw)
                            and _scan_overlaps_map_bbox(gmap, L, prior_ekf, wide_xy, wide_yaw,
                                                        min_overlap=min(relock_min_pts, 16))):
                        last_wide_w = w_now
                        prior_w, _ = search(gmap, L, prior_ekf, xy=wide_xy, yaw_deg=wide_yaw)
                        fix_w = icp(gmap, L, prior_w)
                        did_search = 2
                        if _accept_search_fix(need_search, fix, fix_w, prior_ekf, a.lidar_min_inl, a.lidar_min_pts):
                            fix = fix_w
                            prior_icp = prior_w
                            if (fix.get("rank", 0) == 3 and fix.get("inl", 0.0) >= max(a.lidar_min_inl, relock_min_inl)
                                    and fix.get("n", 0) >= relock_min_pts):
                                consec_empty = 0
            dt_ms = (time.time() - c0) * 1e3
            with lock:
                if has_map and escape_to_raw and not sup.lidar_lost:
                    sup.lidar_lost = True
                    sup.lidar_cand_relock = None
                    sup._lidar_err_hist.clear()
                n_now_l = now_s()
                if fix is not None:
                    status = sup.on_lidar_fix(
                        t_scan, fix["pose"], fix["rank"], fix["inl"], fix["n"],
                        now=n_now_l, u_perp=fix.get("u_perp"),
                        lxy=fix.get("lxy"), thr=fix.get("thr"),
                        verified_partial_ok=bool(fix.get("verified_partial_ok", False)),
                        n_d10=fix.get("n_d10"),
                        inl_vis=fix.get("inl_vis"),
                        pierce=_extract_fix_pierce(fix),
                        med_res=fix.get("med_res"),
                    )
                else:
                    status = sup.on_lidar_fix(t_scan, None, 0, 0.0, 0, now=n_now_l)
                m2e = sup.map_to_ekf
                sup_lidar_lost = bool(sup.lidar_lost)
                lf_snap = dict(sup.lidar_fix) if sup.lidar_fix is not None else None
                vs_snap = dict(sup.vio_state) if sup.vio_state is not None else None
                vio_n_f = sup.vio_n_feat(n_now_l)
                vio_pe = sup.last_vio_phys_err
                ekf_susp = bool(n_now_l < sup.ekf_vel_suspect_until)
                active_src = sup.active_source
                sup_odom_anchored = bool(sup._odom_ever_anchored)
                last_r3_t = sup.lidar_last_r3_t
                last_r3_xy = sup.lidar_last_r3_xy
                ek_vs = sup.ekf_at(vs_snap["stamp"]) if (vs_snap is not None and vs_snap.get("usable")) else None
                wz_cur = float(sup.ekf_yaw_rate) if math.isfinite(sup.ekf_yaw_rate) else 0.0
                if shadow is not None and status in ("init", "ok", "relock"):
                    shadow.lidar(n_now_l, sup.lidar_fix)
                st["icp_ms"].append(dt_ms)
            # LocalSubmapOdom: anchor silently on global rank-3 lidar or healthy VIO (0 ms ICP);
            # step only when BOTH global lidar and VIO are unavailable to bridge out-of-map blackouts.
            vio_ok_for_anchor = (
                vs_snap is not None and vs_snap.get("usable") and int(vs_snap.get("q", 0)) >= 65
                and math.isfinite(float(vs_snap["x"])) and math.isfinite(float(vs_snap["y"]))
                and math.isfinite(float(vs_snap["yaw"])) and abs(t_scan - float(vs_snap["stamp"])) <= 0.5
            )
            vio_ned_at_scan = None
            if vio_ok_for_anchor:
                vx_s, vy_s, vyaw_s = float(vs_snap["x"]), float(vs_snap["y"]), float(vs_snap["yaw"])
                if ek_vs is not None:
                    dex_v, dey_v = ek[0] - ek_vs[0], ek[1] - ek_vs[1]
                    if math.hypot(dex_v, dey_v) <= 0.50:
                        vx_s += dex_v
                        vy_s += dey_v
                        vyaw_s = wrap_pi(vyaw_s + wrap_pi(ek[8] - ek_vs[8]))
                vio_ned_at_scan = (vx_s, vy_s, vyaw_s)
            if drift is not None:
                if status in ("init", "ok", "relock") and fix is not None and fix["rank"] == 3 and lf_snap is not None:
                    drift.anchor((lf_snap["x"], -lf_snap["y"], -lf_snap["yaw"]))
            if local_odom is not None:
                if status in ("init", "ok", "relock") and fix is not None and fix["rank"] == 3 and lf_snap is not None:
                    local_odom.anchor(t_scan, (lf_snap["x"], -lf_snap["y"], -lf_snap["yaw"]),
                                      odom_flu, L_body=L_aug, epoch=lo_epoch, frame=ekf_epoch)
                elif vio_ned_at_scan is not None and not ekf_susp:
                    local_odom.anchor(t_scan, (vio_ned_at_scan[0], -vio_ned_at_scan[1], -vio_ned_at_scan[2]),
                                      odom_flu, L_body=L_aug, epoch=lo_epoch, frame=ekf_epoch)
                elif (active_src != "none" or sup_odom_anchored) and not ekf_susp and status not in ("init", "ok", "relock"):
                    # a scan from before the reset has its pose in the old frame: leave it out
                    res_lo = None if before_rst else local_odom.step(t_scan, L_aug, odom_flu, epoch=lo_epoch, frame=ekf_epoch)
                    if p_dr is not None:  # LocalSubmapOdom stops for good a few metres on (gauss_odom.py)
                        res_lo = drift.bridge_fix(p_dr)
                    if res_lo is not None and res_lo["rank"] in (2, 3):
                        p_lo = res_lo["pose"]
                        up_lo = res_lo.get("u_perp")
                        up_ned = ((float(up_lo[0]), -float(up_lo[1]))
                                  if (up_lo is not None and len(up_lo) >= 2) else None)
                        with lock:
                            lo_st = sup.on_lidar_odom(
                                t_scan, float(p_lo[0]), -float(p_lo[1]), wrap_pi(-float(p_lo[2])),
                                res_lo["sigma_xy"], res_lo["inl"], res_lo["n"], res_lo["rank"],
                                res_lo["age_s"], res_lo["dist_m"], now=now_s(), u_perp=up_ned,
                                max_s=res_lo.get("max_s"), max_dist=res_lo.get("max_dist"),
                            )
                            if shadow is not None and lo_st == "ok" and sup.lidar_odom_fix is not None:
                                shadow.lidar_odom(now_s(), sup.lidar_odom_fix)
                    # Periodically (~2.0 s) attempt dense local-submap-to-global relock back onto gmap
                    if (has_map and sup_lidar_lost and len(getattr(local_odom, "kfs", ())) >= 4
                            and (w_now - last_submap_relock_w) >= 2.0):
                        last_submap_relock_w = w_now
                        res_sr = _try_submap_global_relock(
                            _scan_loc_mod, local_odom, gmap, prior_ekf,
                            min_inl=a.lidar_min_inl, map_to_ekf=m2e,
                        )
                        if res_sr is not None:
                            with lock:
                                sr_st = sup.on_submap_relock(
                                    t_scan, res_sr["pose"], res_sr["rank"], res_sr["inl"], res_sr["n"],
                                    now=now_s(), lxy=res_sr.get("lxy"), thr=res_sr.get("thr"),
                                )
                                if sr_st in ("relock", "ok", "init") and shadow is not None and sup.lidar_fix is not None:
                                    shadow.lidar(now_s(), sup.lidar_fix)
            if status == "relock_wait" and fix is not None:
                relock_hint = (np.array(fix["pose"], dtype=float), np.array(prior_ekf, dtype=float), w_now)
            elif status in ("relock", "ok", "init"):
                relock_hint = None
            if has_map and auto_map.status == "matched":
                auto_map.note_status(status)
                frame = scan_frame(t_scan)
                if frame is not None:
                    auto_map.add_probe(t_scan, L_raw, ek, frame)
                if auto_map.check_due(t_scan):
                    auto_map.searching_bg = True
                    threading.Thread(target=check_auto_map, daemon=True).start()
            if auto_map.mode == "auto" and auto_map.active_map_path and not auto_map.updating_bg and not auto_map.searching_bg:
                spd_xy = math.hypot(ek[3], ek[4])
                tilt_d = math.degrees(math.hypot(ek[6], ek[7]))
                ext_trig = False
                if fix is not None:
                    ext_trig = auto_map.record_fix(
                        t_scan, L_raw, fix["pose"], prior_ekf, status, fix["rank"], fix["inl"],
                        spd_xy, tilt_d, gmap, lxy=fix.get("lxy"), raw_ekf=raw_ekf_map,
                    )
                if (not ext_trig and m2e is not None and vio_ned_at_scan is not None
                        and (fix is None or fix["rank"] != 3 or status not in ("init", "ok", "relock"))
                        and last_r3_t is not None and last_r3_xy is not None):
                    tx_m, ty_m, dyaw_m = m2e
                    rx_v, ry_v = rot2_xy(-dyaw_m, vio_ned_at_scan[0] - tx_m, vio_ned_at_scan[1] - ty_m)
                    pose_map_vio = (rx_v, -ry_v, wrap_pi(-(vio_ned_at_scan[2] - dyaw_m)))
                    ext_trig = auto_map.record_frontier_scan(
                        t_scan, L_raw, pose_map_vio, spd_xy, tilt_d, wz_cur, gmap,
                        vio_q=int(vs_snap.get("q", 0)),
                        vio_n_feat=(int(vio_n_f) if vio_n_f is not None else 0),
                        vio_phys_err=vio_pe, ekf_suspect=ekf_susp,
                        dt_since_r3=(t_scan - last_r3_t),
                        dist_since_r3=math.hypot(vio_ned_at_scan[0] - last_r3_xy[0],
                                                 vio_ned_at_scan[1] - last_r3_xy[1]),
                    )
                if ext_trig:
                    auto_map.updating_bg = True
                    threading.Thread(target=extend_auto_map, args=(t_scan, gmap), daemon=True).start()
            elif (auto_map.mode != "auto" and self_map is not None and sm_active and fix is not None
                    and not mapst.get("rebuilding")
                    and self_map.grow(t_scan, L_raw, fix["pose"], status, fix["rank"], fix["inl"])):
                mapst["rebuilding"] = True
                threading.Thread(target=rebuild_self_map, args=(t_scan,), daemon=True).start()

            if lidar_log is not None:
                tx, ty, tdy = m2e if m2e is not None else (NAN, NAN, NAN)
                if fix is not None:
                    rk = int(fix["rank"])
                    nm = int(fix["n"])
                    inl = float(fix["inl"])
                    lxy = fix.get("lxy", [NAN, NAN])
                    lam = fix.get("lam", [NAN, NAN, NAN])
                    thr = float(fix.get("thr", NAN))
                    pm = fix["pose"]
                    up = fix.get("u_perp")
                    upx = float(up[0]) if up is not None else NAN
                    upy = float(up[1]) if up is not None else NAN
                    lidar_log.write(
                        "%.3f,%s,%d,%d,%d,%.3f,%.2f,%.2f,%.2f,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%d\n"
                        % (t_scan, status, rk, n_raw, nm, inl, float(lxy[0]), float(lxy[1]), float(lam[2]), thr,
                           float(pm[0]), float(pm[1]), float(pm[2]),
                           float(prior_ekf[0]), float(prior_ekf[1]), float(prior_ekf[2]),
                           float(prior_icp[0]), float(prior_icp[1]), float(prior_icp[2]),
                           float(tx), float(ty), float(tdy), upx, upy, dt_ms, did_search)
                    )
                else:
                    lidar_log.write(
                        "%.3f,%s,0,%d,0,0.00,nan,nan,nan,nan,nan,nan,nan,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,nan,nan,%.2f,%d\n"
                        % (t_scan, status, n_raw, float(prior_ekf[0]), float(prior_ekf[1]), float(prior_ekf[2]),
                           float(prior_icp[0]), float(prior_icp[1]), float(prior_icp[2]),
                           float(tx), float(ty), float(tdy), dt_ms, did_search)
                    )

            if scan_log is not None and fix is not None:
                is_key = status in ("init", "relock", "low_rank", "outlier", "relock_far", "relock_yaw",
                                    "relock_sparse", "relock_weak")
                if status in ("low_rank", "outlier", "relock_far", "relock_yaw", "relock_sparse", "relock_weak"):
                    if t_scan - last_err_snap.get(status, -1e18) < 1.5:
                        is_key = False
                    else:
                        last_err_snap[status] = t_scan
                is_per = (a.scan_snap_s > 0.0 and (t_scan - last_snap_t >= a.scan_snap_s))
                if is_key or is_per:
                    last_snap_t = t_scan
                    up = fix.get("u_perp")
                    lxy = fix.get("lxy", [0.0, 0.0])
                    lam = fix.get("lam", [0.0, 0.0, 0.0])
                    snap_obj = {
                        "t_scan": round(float(t_scan), 3),
                        "status": status,
                        "rank": int(fix["rank"]),
                        "n_raw": int(n_raw),
                        "n": int(fix["n"]),
                        "inl": round(float(fix["inl"]), 3),
                        "lxy": [round(float(lxy[0]), 2), round(float(lxy[1]), 2)],
                        "lam": [round(float(lam[0]), 2), round(float(lam[1]), 2), round(float(lam[2]), 2)],
                        "thr": round(float(fix.get("thr", 0.0)), 2),
                        "pose_map": [round(float(v), 4) for v in fix["pose"]],
                        "prior_ekf": [round(float(v), 4) for v in prior_ekf],
                        "prior_icp": [round(float(v), 4) for v in prior_icp],
                        "map_to_ekf": [round(float(v), 4) for v in m2e] if m2e is not None else None,
                        "u_perp": [round(float(up[0]), 4), round(float(up[1]), 4)] if up is not None else None,
                        "did_search": did_search,
                        "icp_ms": round(float(dt_ms), 2),
                        "L": [[round(float(pt[0]), 3), round(float(pt[1]), 3)] for pt in L],
                    }
                    scan_log.write(json.dumps(snap_obj) + "\n")

    odom_subs = {}

    def land_state(sup_):
        return eval_land_state(st, fcs, sup_)

    def tick():
        timing.mark("tick")
        if (not st["legacy_sub"] and st["odom_rx"] == 0
                and st["lpos_first_w"] is not None and (time.monotonic() - st["lpos_first_w"]) > 1.5):
            st["legacy_sub"] = True
            for k in list(odom_subs):
                unsubscribe(odom_subs.pop(k))
            print("pos_supervisor: no vehicle_odometry 1.5 s after lpos -> falling back to vehicle_attitude + vehicle_angular_velocity",
                  flush=True)
            subscribe(VehicleAttitude, "/fmu/out/vehicle_attitude", on_att, qos, raw=True)
            subscribe(VehicleAngularVelocity, "/fmu/out/vehicle_angular_velocity", on_ang_vel, qos, raw=True)
        if poll is not None:
            poll.drain()   # EKF, belly and VIO state as fresh as possible for this publish
        if not st["ts_ok"] or st["off_us"] is None:
            timing.mark("wait_sync")
            return
        n = now_s()
        if n <= 0.0:
            timing.mark("wait_clock", n)
            return
        with lock:
            hold, low_h, zero_v = land_state(sup)
            sup.set_land_hold(hold)
            stt = fcs.get("status") or {}
            stt_m = stt.get("_m")
            stt_ok = (time.monotonic() - stt_m < 3.0) if stt_m is not None else (time.time() - stt.get("_t", 0.0) < 3.0)
            sup.auto_nav = stt_ok and (stt.get("nav_state") in (3, 5, 14))
            if belly is not None:
                belly.ground = hold and low_h
            cal_ok = (not hold) and (n >= sup.ekf_vel_suspect_until)
            bv_raw = belly.velocity(n, cal_ok=cal_ok) if belly is not None else None
            belly_cal_active = bool(belly is not None and getattr(belly, "online_cal", False))
            bv = sup.filter_belly_vel(n, bv_raw, skip_fusion_cal=belly_cal_active) if belly is not None else None
            out = sup.step(n, vel_aiding_ok=(bv is not None))
            if shadow is not None:
                if hold:
                    shadow.reset()
                elif bv is not None and sup.ekf_yaw is not None and shadow.fc:
                    fc_last = shadow.fc[-1][0]
                    if -0.025 <= (n - fc_last) <= 0.15:
                        t_bv = min(fc_last, max(shadow.fc[0][0], n - float(a.belly_lat)))
                        if t_bv > shadow.tb:
                            shadow.belly_vel(
                                n, t_bv, bv[0][0], bv[0][1], sup.ekf_yaw,
                                std_v=math.sqrt(max(float(bv[1][0]), float(bv[1][1]), 0.01)),
                            )
                shadow_log.write(shadow.row(n))
            vel_src = "belly" if bv is not None else "none"
            if zero_v and out is not None:
                # on the floor: the drone is not moving (horizontal only; vertical left to the rangefinder)
                bv = ([0.0, 0.0, 0.0], [ZERO_VEL_STD ** 2, ZERO_VEL_STD ** 2, 100.0])
                vel_src = "zero"
            elif bv is None and out is not None and not hold:
                # log25 fallback: keep EV_vel alive from healthy OpenVINS over smooth/blank floors
                bv = sup.vio_velocity(n)
                if bv is not None:
                    vel_src = "vio"
            st["zero_v"] = zero_v
            st["vel_src"] = vel_src
            if out is None and bv is not None:
                # no position source (VIO and lidar both out): send the belly velocity alone, position and
                # attitude NaN (PX4 stops EV position/yaw exactly as when nothing is sent). timestamp_sample
                # stays strictly increasing across both kinds of message.
                t_sample = max(n, sup.last_pub_stamp + 0.05)
                sup.last_pub_stamp = t_sample
                out = {"stamp": t_sample, "pos": [NAN, NAN, NAN], "q": [NAN, NAN, NAN, NAN],
                       "pos_var": [NAN, NAN, NAN], "ori_var": [NAN, NAN, NAN], "quality": 100, "belly_only": True}
        if out is not None:
            # PX4 ev_vel_control.cpp resets its velocity to the vision value when EV yaw fusion (re)starts
            # (yaw_alignment_changed) while EV velocity is being fused: the log67 kick. So the first 0.3 s of
            # messages that bring attitude back after none (or after a gap) carry no velocity: PX4 stops EV
            # velocity for that step and restarts it a cycle later without a reset (flow / EV position active).
            q_ok = all(math.isfinite(x) for x in out["q"])
            if q_ok and (not st.get("q_prev_ok") or n - st.get("last_emit_n", -1e9) > 0.35):
                st["vel_block_until"] = n + 0.3
            st["q_prev_ok"] = q_ok
            st["last_emit_n"] = n
            if bv is not None and n < st.get("vel_block_until", -1e9):
                bv = None
                st["vel_src"] = "none"
            emit_out(out, n, bv)
        else:
            timing.mark("no_output", n)

    def sub_first(msg_type, names, cb, q, raw=False, keep_all=True):
        """Subscribe to candidate topic names (e.g. unversioned + _v1) and prune unused ones on first msg."""
        if len(names) == 1:
            return {names[0]: subscribe(msg_type, names[0], cb, q, raw=raw, keep_all=keep_all)}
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

    # Subscriptions
    if a.legacy_att_sub:
        subscribe(VehicleAttitude, "/fmu/out/vehicle_attitude", on_att, qos, raw=True)
        subscribe(VehicleAngularVelocity, "/fmu/out/vehicle_angular_velocity", on_ang_vel, qos, raw=True)
    else:
        odom_subs = sub_first(VehicleOdometry, ("/fmu/out/vehicle_odometry", "/fmu/out/vehicle_odometry_v1"),
                              on_odom, qos, raw=True)
    sub_first(VehicleLocalPosition, ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"),
              on_lpos, qos, raw=True)
    subscribe(ManualControlSetpoint, "/fmu/out/manual_control_setpoint", on_rc, qos, raw=True)

    # Extra FC status topics for flight_console / preflight compatibility (raw + 5 Hz throttle
    # avoids deserializing Python ROS messages at full PX4 rate on the single-threaded Nano executor)
    bad = {}

    bat_i_state = [None, None]  # [filt_a, last_mono]

    def keep(key, cls, fields=None, true_bools=False):
        last_w = [0.0]

        def cb(raw):
            w_now = time.monotonic()
            if w_now - last_w[0] < 0.18:
                return
            last_w[0] = w_now
            # status topics only feed the console: a message that does not match this px4_msgs build
            # must not kill the EV publisher ("rmw_serialize: invalid data size" killed it twice on
            # 2026-12-08, ~45 s after start, both times with no VIO to the FC afterwards)
            try:
                m = deserialize_message(raw, cls)
            except Exception as e:
                bad[key] = bad.get(key, 0) + 1
                if bad[key] in (1, 100, 1000):
                    print("pos_supervisor: %s message %d not readable (%s): ignored" % (key, bad[key], e), flush=True)
                return
            d = {"_t": time.time(), "_m": w_now}
            if true_bools:
                d["set"] = [f for f, ty in m.get_fields_and_field_types().items()
                            if ty == "boolean" and getattr(m, f)]
            for f in fields or ():
                if not hasattr(m, f):
                    continue
                v = getattr(m, f)
                if isinstance(v, bool):
                    d[f] = bool(v)
                elif isinstance(v, float):
                    d[f] = round(float(v), 3) if math.isfinite(v) else None
                elif isinstance(v, int):
                    d[f] = int(v)
                else:
                    d[f] = v
            if key == "status":
                prev = fcs.get("status", {})
                new_arm = d.get("arming_state") == 2 and (
                    prev.get("arming_state") != 2 or prev.get("armed_time") != d.get("armed_time"))
                d["_arm_epoch"] = prev.get("_arm_epoch", 0) + int(new_arm)
                d["_joined"] = d.get("arming_state") == 2 and (not prev or bool(prev.get("_joined") and not new_arm))
                if "arming_state" in d:
                    sup.armed = d["arming_state"] == 2
            elif key == "battery":
                dt_b = (w_now - bat_i_state[1]) if bat_i_state[1] is not None else None
                bat_i_state[1] = w_now
                filt = smooth_battery_current(bat_i_state[0], d.get("current_a"), dt_b, tau=1.0)
                bat_i_state[0] = filt
                if filt is not None and math.isfinite(filt):
                    d["current_filt_a"] = round(max(0.0, filt), 2)
            fcs[key] = d
        return cb

    for key, typ, names, fields, tb in (
            ("status", "VehicleStatus", ("vehicle_status", "vehicle_status_v1"),
             ("arming_state", "armed_time", "nav_state", "pre_flight_checks_pass", "failsafe", "usb_connected"), False),
            ("battery", "BatteryStatus", ("battery_status", "battery_status_v1"),
             ("connected", "voltage_v", "current_a", "current_average_a", "remaining", "cell_count", "warning"), False),
            ("ekf", "EstimatorStatusFlags", ("estimator_status_flags",),
             ("cs_tilt_align", "cs_yaw_align", "cs_ev_pos", "cs_ev_yaw", "cs_ev_vel", "cs_ev_hgt", "cs_baro_hgt",
              "cs_rng_hgt", "cs_opt_flow", "cs_baro_fault", "cs_rng_fault", "cs_rng_stuck", "cs_vehicle_at_rest",
              "cs_inertial_dead_reckoning", "fs_bad_acc_vertical", "fs_bad_acc_clipping"), False),
            ("land", "VehicleLandDetected", ("vehicle_land_detected",), ("landed", "ground_contact"), False),
            ("failsafe", "FailsafeFlags", ("failsafe_flags",), (), True)):
        t_cls = getattr(px4m, typ, None)
        if t_cls is None:
            continue
        # PX4 names a topic <name>_v<MESSAGE_VERSION> when the version is > 0: take the suffix from the
        # px4_msgs in the image (px4_msgs_update.sh keeps it equal to the firmware's; v1.18 VehicleStatus = v4)
        ver = int(getattr(t_cls, "MESSAGE_VERSION", 0) or 0)
        if ver > 0:
            names = tuple(names) + tuple("%s_v%d" % (nm, ver) for nm in names[:1] if "%s_v%d" % (nm, ver) not in names)
        sub_first(t_cls, tuple("/fmu/out/" + nm for nm in names), keep(key, t_cls, fields, tb), qos, raw=True,
                  keep_all=False)

    # Optional ESC telemetry (/fmu/out/esc_status, requires PX4 dds_topics.yaml patch; absent on stock v1.18)
    esc_cls = getattr(px4m, "EscStatus", None)
    if esc_cls is not None:
        esc_last_w = [0.0]

        def on_esc(raw):
            w_now = time.monotonic()
            if w_now - esc_last_w[0] < 0.25:
                return
            esc_last_w[0] = w_now
            try:
                m = deserialize_message(raw, esc_cls)
            except Exception as e:
                bad["esc"] = bad.get("esc", 0) + 1
                if bad["esc"] in (1, 100, 1000):
                    print("pos_supervisor: esc message %d not readable (%s): ignored" % (bad["esc"], e), flush=True)
                return
            bat_d = fcs.get("battery") or {}
            bat_age = (w_now - bat_d["_m"]) if "_m" in bat_d else (time.time() - bat_d.get("_t", 0.0))
            bat_v = bat_d.get("voltage_v") if (bat_age < 5.0) else None
            d = parse_esc_status(m, bat_v=bat_v)
            d["_t"] = time.time()
            d["_m"] = w_now
            fcs["esc"] = d

        esc_names = ("esc_status",)
        esc_ver = int(getattr(esc_cls, "MESSAGE_VERSION", 0) or 0)
        if esc_ver > 0:
            esc_names = esc_names + ("esc_status_v%d" % esc_ver,)
        sub_first(esc_cls, tuple("/fmu/out/" + nm for nm in esc_names), on_esc, qos, raw=True, keep_all=False)

    if not a.no_vio:
        subscribe(PoseWithCovarianceStamped, a.pose_topic, on_vio, 1)
        if not a.no_features:
            sup.feats = {"msckf": (-1e9, 0), "slam": (-1e9, 0)}
            for kind in ("msckf", "slam"):
                def _on_feat(b, k=kind):
                    n = now_s()
                    with lock:
                        sup.on_features(k, cloud_count(b), n)
                subscribe(PointCloud2, a.points_prefix + kind, _on_feat, 1, raw=True, keep_all=False)

    if lidar_enabled:
        if sense is not None:
            sense.subscribe(LaserScan, a.scan_topic, on_scan, qos_profile_sensor_data, keep_all=False)
        else:
            node.create_subscription(LaserScan, a.scan_topic, on_scan, qos_profile_sensor_data)
        if a.depth_vlidar and a.depth_topic:
            from sensor_msgs.msg import Image as _RosImage

            # Only kept as bytes: a picture is used when a scan has under 20 points, which is rare, and lidar_worker
            # decodes it then. Until 2026-12-30 every 614 kB picture was turned into a Python message and copied.
            def on_depth(raw):
                newest_depth["data"] = raw

            if sense is not None:
                sense.subscribe(_RosImage, a.depth_topic, on_depth, qos_profile_sensor_data, raw=True, keep_all=False)
            else:
                node.create_subscription(_RosImage, a.depth_topic, on_depth, qos_profile_sensor_data, raw=True)
        threading.Thread(target=lidar_worker, daemon=True).start()

    def report():
        with lock:
            lag = sorted(st["lag"])
            vio_age = sorted(st["vio_age"])
            icp_ms = sorted(st["icp_ms"])
            pub_n = st["pub_n"]
            st["pub_n"], st["lag"], st["vio_age"], st["icp_ms"] = 0, [], [], []
            src = sup.active_source
            hh = sup.hover_hold
            lo = sup.last_out
            ep = list(sup.ekf_pos) if sup.ekf_pos is not None else None
            vs = dict(sup.vio_state) if sup.vio_state is not None else None
            lf = dict(sup.lidar_fix) if sup.lidar_fix is not None else None
            reanc = sup.reanchors
            dr_st, sup.drift_stat = sup.drift_stat, {}
            dr_err, dr_mv = sup.drift_err, sup.drift_moved
            rst = dict(sup.ekf_rst_counts)
            vel_src = st.get("vel_src", "none")
            epois = sup.ekf_poison_events
        parts = ["sent %d in 5 s" % pub_n]
        if lag:
            parts.append("lag med %.0f ms" % (lag[len(lag) // 2] * 1e3))
        if vio_age:
            parts.append("vio_age %.0f ms" % (vio_age[len(vio_age) // 2] * 1e3))
        if not st["ts_ok"]:
            parts.append("waiting PX4 timesync")
        parts.append("src=%s%s vel=%s" % (src, "(hover)" if hh else "", vel_src))
        if lo is not None:
            parts.append("std=%.2f corr=%.2f innov=%.2f" % (lo["pos_std"], lo["corr_m"], lo["innov_m"]))
        if lf is not None:
            parts.append("lidar r%d inl=%.2f n=%d" % (lf["rank"], lf["inl"], lf["n"]))
        if icp_ms:
            parts.append("icp %.0f ms" % icp_ms[len(icp_ms) // 2])
        if vs is not None:
            parts.append("vio q=%d %s" % (vs["q"], vs["why"]))
        if ep is not None:
            parts.append("EKF %+.2f %+.2f" % (ep[0], ep[1]))
        if dr_st:
            parts.append("drift %s err=%.2f moved=%.2f" % (
                ",".join("%s:%d" % kv for kv in sorted(dr_st.items())), dr_err, dr_mv))
        parts.append("reanc=%d ekf_rst=%d/%d/%d%s" % (
            reanc, rst["xy"], rst["vxy"], rst["hdg"],
            (" pois=%d" % epois) if epois else ""))
        print("pos_supervisor: " + " | ".join(parts), flush=True)

    def write_state():
        now_w = time.time()
        now_m = time.monotonic()
        with lock:
            while st["s_hist"] and now_m - st["s_hist"][0][0] > 2.0:
                st["s_hist"].popleft()
            win = min(2.0, max(now_m - st["s_t0"], 0.2))
            lags = sorted(x[1] for x in st["s_hist"])
            rate_hz = round(len(st["s_hist"]) / win, 1)
            lag_ms = round(lags[len(lags) // 2] * 1e3) if lags else None
            lo = dict(sup.last_out) if sup.last_out is not None else None
            vs = dict(sup.vio_state) if sup.vio_state is not None else None
            lf = dict(sup.lidar_fix) if sup.lidar_fix is not None else None
            m2e_now, ek_now = sup.map_to_ekf, sup.ekf_at(now_s())
            ep = list(sup.ekf_pos) if sup.ekf_pos is not None else None
            ev = list(sup.ekf_vel) if sup.ekf_vel is not None else None
            ep_t = sup.ekf_lpos_t
            src = sup.active_source
            hh = sup.hover_hold
            reanc = sup.reanchors
            sess = sup.vio_sessions
            now_ros_s = now_s()
            vio_nf_s = sup.vio_n_feat(now_ros_s)
            lid_n_raw_s = sup.lidar_n_raw
            lid_n_sup_s = sup.lidar_superscan_n
            lo_fix_s = dict(sup.lidar_odom_fix) if sup.lidar_odom_fix is not None else None
            fusion_snap = sup.fusion_ekf.snapshot()
            vr_last_t = sup.visual_reloc_last_t
            vr_n = int(sup.visual_reloc_n)
            sr_n = int(sup.submap_relock_n)
        o = {
            "t": now_w,
            "rate_hz": rate_hz,
            "lag_ms": lag_ms,
            "session": sess,
            "waiting_fc": not st["ts_ok"],
            "source": src,
            "vel_src": st.get("vel_src", "none"),
            "ekf_vel_suspect": bool(now_ros_s < sup.ekf_vel_suspect_until),
            "hover_hold": hh,
            "reanchors": reanc,
            "vio_n_feat": vio_nf_s,
            "lidar_n_raw": lid_n_raw_s,
            "lidar_superscan_n": lid_n_sup_s,
            "lidar_odom_age_s": (round(float(lo_fix_s["age_s"]), 2)
                                 if (src == "lidar_odom" and lo_fix_s is not None) else 0.0),
            "fusion_s_belly": round(float(fusion_snap["s_belly"]), 4),
            "fusion_theta_belly_deg": round(float(fusion_snap["theta_belly_deg"]), 2),
            "visual_reloc_age_s": (round(max(0.0, float(now_ros_s) - float(vr_last_t)), 2)
                                   if (vr_last_t is not None and math.isfinite(float(now_ros_s))) else None),
            "visual_reloc_n": vr_n,
            "submap_relock_n": sr_n,
            "tech": {
                "fusion_ekf": bool(a.fusion_ekf),
                "online_cal": bool(belly is not None and getattr(belly, "online_cal", False)),
                "depth_vlidar": bool(a.depth_vlidar),
                "lidar_window": int(a.lidar_window),
                "home_anchor": bool(not a.no_home_anchor),
            },
        }
        if self_map is not None:
            o["self_map"] = self_map.status()
            # the map in use was built since this arming, in the EKF's own frame. From the next arming on it counts as a saved map: the EKF may
            # have drifted on the ground, the map then moves it in flight, and RTH pictures from before and after do not fit together
            own = mapst.get("own_map")
            o["map_self"] = own is not None and own[0] == (fcs.get("status") or {}).get("_arm_epoch")
        o["auto_map"] = auto_map.status_dict()
        o["map_place"] = map_place(auto_map, m2e_now, ek_now)
        if vs is not None:
            o["vio_q"] = vs["q"]
            o["vio_why"] = vs["why"] or ""
        if lo is not None and lo.get("vio_age") is not None:
            o["vio_age_ms"] = round(lo["vio_age"] * 1e3)
        if src != "none" and lo is not None:
            o.update({
                "q": int(lo.get("quality", 100)),
                "why": src,
                "pos_std": round(lo["pos_std"], 3),
                "corr_m": round(lo["corr_m"], 3),
                "innov_m": round(lo["innov_m"], 3),
                "vio_pos": [round(v, 3) for v in lo["pos"]],
                "vio_yaw": round(lo["pub_yaw"], 3),
            })
        elif vs is not None:
            o.update({"q": vs["q"], "why": vs["why"] or "none"})
            if math.isfinite(vs["x"]) and math.isfinite(vs["y"]):
                o["vio_pos"] = [round(vs["x"], 3), round(vs["y"], 3), round(ep[2], 3) if ep else 0.0]
                o["vio_yaw"] = round(vs["yaw"], 3)
        else:
            o.update({"q": 0, "why": "no vio"})
        if lf is not None:
            o.update({"lidar_rank": lf["rank"], "lidar_inl": round(lf["inl"], 2), "lidar_n": lf["n"]})
        if ep is not None and ep_t is not None:
            o.update({
                "ekf_age": round(now_s() - ep_t, 2),
                "ekf_pos": [round(v, 3) for v in ep],
                "ekf_vel": [round(v, 3) for v in ev],
            })
        if st["att"] is not None:
            r, p, y = rpy_from_q_wxyz(*st["att"][1])
            o["att_deg"] = [round(math.degrees(r), 1), round(math.degrees(p), 1), round(math.degrees(y), 1)]
        if belly is not None and belly.last is not None:
            with lock:
                o["belly"] = dict(belly.last)
        fcs_snap = dict(fcs)
        o["fc"] = {k: dict((f, v) for f, v in d.items() if f not in ("_t", "_m", "_arm_epoch", "_joined"))
                   for k, d in fcs_snap.items()}
        for k, d in fcs_snap.items():
            age_s = (now_m - d["_m"]) if "_m" in d else (now_w - d["_t"])
            o["fc"][k]["age"] = round(age_s, 2)
        esc_d = o["fc"].get("esc")
        if esc_d and esc_d.get("age", 99.0) < 5.0:
            o["esc_max_c"] = esc_d.get("max_c")
            o["esc_temps_c"] = esc_d.get("temps_c")
            o["esc_edt_suspect"] = bool(esc_d.get("edt_suspect"))
        else:
            o["esc_max_c"] = None
            o["esc_temps_c"] = None
            o["esc_edt_suspect"] = False
        hs = ha_snap[0]
        fc_status = fcs_snap.get("status", {})
        if (hs is not None and hs[0] == fc_status.get("_arm_epoch") and fc_status.get("arming_state") == 2
                and now_m - fc_status["_m"] < 2.0):
            _, m_snap, t_snap, ha = hs
            age_snap = max(0.0, time.monotonic() - m_snap)
            t_err = ha.get("t_err")
            o["home_anchor"] = {
                "ok": bool(ha.get("ok")), "ready": bool(ha.get("ready")), "inside": bool(ha.get("inside")),
                "err_n": ha.get("err_n"), "err_e": ha.get("err_e"),
                "lock_age_s": (round(age_snap + max(0.0, t_snap - t_err), 2) if t_err is not None else None),
                "snap_age_s": round(age_snap, 2), "n_cap": ha.get("n_cap"),
                "last": ha.get("last"), "stats": ha.get("stats"),
            }
        ts_ = ta_snap[0]
        if (ts_ is not None and ts_[0] == fc_status.get("_arm_epoch") and fc_status.get("arming_state") == 2
                and now_m - fc_status["_m"] < 2.0):
            o["trail_anchor"] = dict(ts_[3], snap_age_s=round(max(0.0, time.monotonic() - ts_[1]), 2))
        try:
            d_sf = os.path.dirname(a.state_file)
            if d_sf:
                os.makedirs(d_sf, exist_ok=True)
            tmp = a.state_file + ".tmp"
            try:
                txt = json.dumps(o, allow_nan=False)        # not json.dump(): that uses the slow pure-Python encoder
            except ValueError:                              # a NaN or infinity somewhere: write null there
                txt = json.dumps(_json_safe(o), allow_nan=False)
            with open(tmp, "w") as f:
                f.write(txt)
            os.replace(tmp, a.state_file)
        except (OSError, ValueError):
            pass

    if belly is not None:
        def belly_rx():
            import socket as _socket
            sk = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
            # retry: a supervisor restarted before the old one has exited finds the port busy, and a dead
            # receiver thread meant no belly velocity until the next restart (2026-12-12)
            n_try = 0
            while True:
                try:
                    sk.bind(("127.0.0.1", a.belly_port))
                    break
                except OSError as e:
                    n_try += 1
                    if n_try in (1, 30, 300):
                        print("pos_supervisor: belly udp %d: %s, retrying every 1 s" % (a.belly_port, e), flush=True)
                    time.sleep(1.0)
            if n_try:
                print("pos_supervisor: belly udp %d bound after %d s" % (a.belly_port, n_try), flush=True)
            while True:
                try:
                    p = json.loads(sk.recv(2048).decode())
                except (OSError, ValueError):
                    continue
                try:
                    with lock:
                        belly.on_frame(p)
                except Exception:
                    continue
        threading.Thread(target=belly_rx, daemon=True).start()

    if a.visual_reloc_udp > 0:
        def visual_reloc_rx():
            import socket as _socket
            sk = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
            try:
                sk.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
            except OSError:
                pass
            n_try = 0
            while True:
                try:
                    sk.bind(("127.0.0.1", int(a.visual_reloc_udp)))
                    break
                except OSError as e:
                    n_try += 1
                    if n_try in (1, 30, 300):
                        print("pos_supervisor: visual_reloc udp %d: %s, retrying every 1 s" % (
                            a.visual_reloc_udp, e), flush=True)
                    time.sleep(1.0)
            if n_try:
                print("pos_supervisor: visual_reloc udp %d bound after %d s" % (
                    a.visual_reloc_udp, n_try), flush=True)
            print("pos_supervisor: visual reloc UDP listening on 127.0.0.1:%d (fusion_ekf=%s)" % (
                a.visual_reloc_udp, bool(a.fusion_ekf)), flush=True)
            while True:
                try:
                    pkt = json.loads(sk.recv(2048).decode())
                except (OSError, ValueError):
                    continue
                if not isinstance(pkt, dict):
                    continue
                try:
                    t_v = float(pkt.get("t", now_s()))
                    xv = float(pkt["x"])
                    yv = float(pkt["y"])
                    yawv = float(pkt["yaw"])
                    sxy = float(pkt.get("std_xy", 0.15))
                    syaw = float(pkt.get("std_yaw", 0.06))
                    ninl = int(pkt.get("n_inliers", 30))
                    src_v = str(pkt.get("source", "xfeat_ir"))
                    frame_v = str(pkt.get("frame", "ned"))
                    with lock:
                        sup.on_visual_reloc(t_v, xv, yv, yawv, std_xy=sxy, std_yaw=syaw,
                                            n_inliers=ninl, source=src_v, now=now_s(), frame=frame_v)
                except (KeyError, TypeError, ValueError):
                    continue
        threading.Thread(target=visual_reloc_rx, daemon=True).start()

    loop.create_timer(1.0 / a.rate, tick)
    if poll is not None:
        loop.create_timer(1.0 / a.poll_hz, poll.drain)
        if lidar_enabled:
            loop.create_timer(1.0 / max(50.0, a.poll_hz), sense.drain)
    loop.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    if a.state_file:
        loop.create_timer(0.2, write_state, clock=Clock(clock_type=ClockType.STEADY_TIME))

    try:
        if poll is not None:
            loop.spin()
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if self_map_worker is not None:
            self_map_worker.close()
        if poll is not None:
            poll.close()
            sense.close()
        node.destroy_node()
        if belly is not None:
            belly.close()
        if log_f is not None:
            log_f.close()
        if shadow_log is not None:
            shadow_log.close()
        if lidar_log is not None:
            lidar_log.close()
        if scan_log is not None:
            scan_log.close()
        timing.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
