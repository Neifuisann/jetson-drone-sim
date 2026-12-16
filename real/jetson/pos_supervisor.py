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
  --pos-std-hover 0.20 m / --pos-std-lidar 0.35 m / --pos-std-vio 0.45 m
                     Large variance makes fusion gentle by construction (EKF2_EV_NOISE_MD 0 uses
                     max(msg_var, EKF2_EVP_NOISE^2); keep EKF2_EVP_NOISE 0.15 so these pass through).
                     Hover-hold tightens lidar to 0.20 m only when sticks are centred, speed < 0.10 m/s,
                     tilt < 5.0 deg, rank-3 fix, >= 50 matched points, inliers >= 0.60, held >= 0.5 s.
                     Moving or tilted immediately falls back to 0.35 m (lidar) or 0.45 m (VIO).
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
                         dxy<=0.20 m, da<=5 deg, period 8 s) from match min_inl=0.68 so the map actually grows
                         out along the corridor instead of stalling at takeoff (747 occ). Fast local-first
                         takeoff anchor pass cuts matching latency on the Nano.
                     (4) Velocity-aided holdover (--holdover-vel-s 9.0): when belly_vel is actively aiding
                         EKF2, hold EV_pos at pos_std=1.50 m up to 9 s during brief VIO feature dips so PX4
                         does not stop EV_pos and trigger startEvPosFusion() xy_reset_counter++.
                     (5) VIO velocity lag compensation: propagate differentiated OpenVINS velocity forward
                         from its window midpoint (~250 ms behind) via tilt F=ma integral (zero EKF vel feedback).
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
import collections
import json
import math
import multiprocessing
import os
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "loopclose"))

from vio_mavlink import mat_from_quat, matmul, matvec, ov_to_frd, rot_z, wrap_pi, yaw_of  # noqa: E402

NAN = float("nan")
# EV velocity std sent while the drone sits on the floor after a flight (land_state "zero velocity", log146)
ZERO_VEL_STD = 0.03


def cloud_count(b):
    """width x height of a serialized (CDR) sensor_msgs/PointCloud2 without decoding points."""
    e = "<" if b[1] == 1 else ">"
    n = struct.unpack_from(e + "I", b, 12)[0]
    o = 16 + n
    o += (-(o - 4)) % 4
    h, w = struct.unpack_from(e + "II", b, o)
    return h * w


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
    """Scan map_dir for valid saved .npz maps, newest first, capped at max_candidates so Nano RAM/CPU stay lean."""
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
        found.append((st.st_mtime, p))
    found.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in found[:int(max(1, max_candidates))]]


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


def _worker_match_candidates(map_paths, scans_body, ekf_poses, min_inl=0.68, min_pts=24,
                             max_res_m=0.06, min_agree=3):
    """Off-GIL multi-orientation search + multi-scan EKF-motion consensus across saved candidate maps.
    Never false-locks onto a wrong room: requires rank-3 ICP, inl >= min_inl, median residual <= max_res_m,
    and EKF-motion agreement (<= 0.25 m, <= 6 deg) across >= min_agree probe scans."""
    from scan_loc import GridMap, _search_vol, _thick_wall_tables, icp, map_rmax

    t0 = time.time()
    K = len(scans_body)
    if K == 0 or not map_paths:
        return {"matched": False, "candidates_checked": 0, "elapsed": time.time() - t0}
    need_agree = min(int(min_agree), K)
    L0 = np.asarray(scans_body[0], dtype=np.float64)
    if len(L0) < min_pts:
        return {"matched": False, "candidates_checked": 0, "elapsed": time.time() - t0}
    # Subsample L0 to <= 120 beams for fast coarse search; full L0 used in ICP refinement
    step0 = max(1, len(L0) // 120)
    L0_c = L0[::step0]
    ekf_arr = np.asarray(ekf_poses, dtype=np.float64)

    xs_fast = np.arange(-1.5, 1.51, 0.30)
    ys_fast = np.arange(-1.5, 1.51, 0.30)
    yaws_fast = np.radians(np.arange(-20.0, 20.1, 5.0))

    xs_c = np.arange(-2.4, 2.41, 0.40)
    ys_c = np.arange(-2.4, 2.41, 0.40)
    yaws_c = np.radians(np.arange(-180.0, 180.0, 12.0))

    best_win = None  # (score, payload_dict)
    checked = 0

    for path in map_paths:
        try:
            m = GridMap.load(path)
        except Exception:  # noqa: BLE001
            continue
        if m.nx == 0 or m.ny == 0 or int(m.occ.sum()) < 40:
            continue
        checked += 1

        # Build up to 4 well-spaced anchor poses from saved poses (or occupied-cell centroid)
        anchors = []
        poses_ex = (m.extra or {}).get("poses")
        if poses_ex is not None and len(poses_ex) > 0:
            poses_ex = np.asarray(poses_ex, dtype=np.float64)
            if poses_ex.ndim == 2 and poses_ex.shape[1] >= 4:
                for row in poses_ex[::max(1, len(poses_ex) // 40)]:
                    ax, ay, ayaw = float(row[1]), float(row[2]), float(row[3])
                    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(ayaw)):
                        continue
                    if all(math.hypot(ax - p[0], ay - p[1]) >= 2.5 for p in anchors):
                        anchors.append((ax, ay, ayaw))
                        if len(anchors) >= 4:
                            break
        if not anchors:
            oy, ox = np.nonzero(m.occ)
            cx = float(m.origin[0] + (ox.mean() + 0.5) * m.res)
            cy = float(m.origin[1] + (oy.mean() + 0.5) * m.res)
            anchors.append((cx, cy, 0.0))

        def _verify_cands(cands, cur_best):
            if not cands:
                return cur_best, False
            cands.sort(key=lambda x: x[0], reverse=True)
            uniq = []
            for sc0, fx0, r0 in cands:
                p0 = fx0["pose"]
                if all(math.hypot(p0[0] - q[1]["pose"][0], p0[1] - q[1]["pose"][1]) >= 0.25
                       or abs(wrap_pi(p0[2] - q[1]["pose"][2])) >= math.radians(8.0) for q in uniq):
                    uniq.append((sc0, fx0, r0))
                    if len(uniq) >= 3:
                        break
            verified_strong = False
            for _sc0, fx0, r0 in uniq:
                p0 = fx0["pose"]
                dyaw = wrap_pi(float(p0[2]) - float(ekf_arr[0, 2]))
                c_d, s_d = math.cos(dyaw), math.sin(dyaw)
                tx = float(p0[0]) - (c_d * float(ekf_arr[0, 0]) - s_d * float(ekf_arr[0, 1]))
                ty = float(p0[1]) - (s_d * float(ekf_arr[0, 0]) + c_d * float(ekf_arr[0, 1]))
                agree_inls = [float(fx0["inl"])]
                agree_res = [float(r0)]
                for k in range(1, K):
                    Lk = np.asarray(scans_body[k], dtype=np.float64)
                    if len(Lk) < min_pts:
                        continue
                    ek = ekf_arr[k]
                    prx = c_d * float(ek[0]) - s_d * float(ek[1]) + tx
                    pry = s_d * float(ek[0]) + c_d * float(ek[1]) + ty
                    pryaw = wrap_pi(float(ek[2]) + dyaw)
                    fxk = icp(m, Lk, (prx, pry, pryaw))
                    if fxk is None or fxk["rank"] != 3 or fxk["n"] < min_pts or fxk["inl"] < min_inl:
                        continue
                    dxy = math.hypot(float(fxk["pose"][0]) - prx, float(fxk["pose"][1]) - pry)
                    da = abs(wrap_pi(float(fxk["pose"][2]) - pryaw))
                    if dxy > 0.25 or da > math.radians(6.0):
                        continue
                    rk = _scan_med_residual(m, Lk, fxk["pose"])
                    if rk > max_res_m:
                        continue
                    agree_inls.append(float(fxk["inl"]))
                    agree_res.append(float(rk))

                if len(agree_inls) >= need_agree:
                    mean_inl = float(np.mean(agree_inls))
                    mean_res = float(np.mean(agree_res))
                    score = mean_inl - 2.0 * mean_res
                    if cur_best is None or score > cur_best[0]:
                        tw = _thick_wall_tables(m)
                        rm = float(map_rmax(m))
                        ex_out = {"rmax": np.array(rm)}
                        if poses_ex is not None and len(poses_ex) > 0:
                            ex_out["poses"] = poses_ex
                        pl = _grid_to_payload(m, tw, time.time() - t0, extra=ex_out)
                        pl.update({
                            "matched": True,
                            "path": path,
                            "pose0": [float(p0[0]), float(p0[1]), float(p0[2])],
                            "ekf0": [float(ekf_arr[0, 0]), float(ekf_arr[0, 1]), float(ekf_arr[0, 2])],
                            "match_score": round(mean_inl, 3),
                            "mean_res_m": round(mean_res, 4),
                            "n_agree": len(agree_inls),
                            "rmax": rm,
                        })
                        cur_best = (score, pl)
                    if mean_inl >= max(0.80, min_inl + 0.08) and len(agree_inls) >= K and mean_res <= max_res_m:
                        verified_strong = True
                if (cur_best is not None and cur_best[1]["match_score"] >= 0.84
                        and cur_best[1]["n_agree"] >= K and cur_best[1]["mean_res_m"] <= max_res_m):
                    verified_strong = True
                    break
            return cur_best, verified_strong

        # Fast local takeoff-spot pass on anchors[0] first (~5x faster when taking off near prior home);
        # ONLY skip the full 360-deg/all-anchor search after multi-scan consensus confirms a strong lock
        # (never short-circuit on single-scan L0 symmetry).
        fast_cands = []
        a0 = anchors[0]
        vol_f, dxf, dyf, angsf = _search_vol(m, L0_c, a0, xs_fast, ys_fast, yaws_fast, sigma=0.20)
        if vol_f.size > 0:
            Mf = len(dxf)
            flat_f = vol_f.ravel()
            top_f = np.argsort(flat_f)[-min(len(flat_f), 32):][::-1]
            picked_f = []
            for fi in top_f:
                ia, im = int(fi // Mf), int(fi % Mf)
                cx_, cy_, ca_ = float(dxf[im]), float(dyf[im]), float(angsf[ia])
                if all(abs(cx_ - px_) >= 0.40 or abs(cy_ - py_) >= 0.40
                       or abs(wrap_pi(ca_ - pa_)) >= math.radians(10.0) for px_, py_, pa_ in picked_f):
                    picked_f.append((cx_, cy_, ca_))
                    if len(picked_f) >= 4:
                        break
            for cx_, cy_, ca_ in picked_f:
                fx0 = icp(m, L0, (cx_, cy_, ca_))
                if fx0 is None or fx0["rank"] != 3 or fx0["n"] < min_pts or fx0["inl"] < min_inl:
                    continue
                r0 = _scan_med_residual(m, L0, fx0["pose"])
                if r0 <= max_res_m:
                    fast_cands.append((fx0["inl"] - 2.0 * r0, fx0, r0))

        best_win, fast_verified = _verify_cands(fast_cands, best_win)

        # Coarse 360-deg search + top-6 NMS peaks -> full ICP refinement on L0 (skipped ONLY if multi-scan consensus verified)
        if not fast_verified:
            cand_fixes = []
            for anc in anchors:
                vol, dx, dy, angs = _search_vol(m, L0_c, anc, xs_c, ys_c, yaws_c, sigma=0.25)
                M = len(dx)
                flat = vol.ravel()
                if len(flat) == 0:
                    continue
                topk = 6
                cand_n = min(len(flat), max(topk * 20, 120))
                top_idx = np.argpartition(flat, -cand_n)[-cand_n:]
                top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
                picked = []
                for fi in top_idx:
                    ia = int(fi // M)
                    im = int(fi % M)
                    cx_, cy_, ca_ = float(dx[im]), float(dy[im]), float(angs[ia])
                    if all(abs(cx_ - px_) >= 0.45 or abs(cy_ - py_) >= 0.45
                           or abs(wrap_pi(ca_ - pa_)) >= math.radians(15.0) for px_, py_, pa_ in picked):
                        picked.append((cx_, cy_, ca_))
                        if len(picked) >= topk:
                            break
                for cx_, cy_, ca_ in picked:
                    fx0 = icp(m, L0, (cx_, cy_, ca_))
                    if fx0 is None or fx0["rank"] != 3 or fx0["n"] < min_pts or fx0["inl"] < min_inl:
                        continue
                    r0 = _scan_med_residual(m, L0, fx0["pose"])
                    if r0 <= max_res_m:
                        cand_fixes.append((fx0["inl"] - 2.0 * r0, fx0, r0))
            best_win, _ = _verify_cands(cand_fixes, best_win)

        if (best_win is not None and best_win[1]["match_score"] >= 0.84
                and best_win[1]["n_agree"] >= K and best_win[1]["mean_res_m"] <= max_res_m):
            break

    if best_win is None:
        return {"matched": False, "candidates_checked": checked, "elapsed": time.time() - t0}
    res_pl = best_win[1]
    res_pl["candidates_checked"] = checked
    res_pl["elapsed"] = time.time() - t0
    return res_pl


def _worker_extend_grid(old_pts_f32, new_pts_f32, poses_f64, res, min_hits, save_path, orig_occ_count,
                        rmax=11.5, old_origin=None):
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
        # Shift 1 cell below lo if already equal so it stays strictly 1-hit (never creates an extra occupied cell)
        if np.all(lo_snap >= lo.astype(float) - 1e-6):
            lo_snap = lo_snap - r_f
        pts_build = np.vstack([pts_build, lo_snap.reshape(1, 2)])

    g = GridMap.build(pts_build, res=float(res), min_hits=int(min_hits))
    occ_new = int(g.occ.sum())
    orig_occ = int(max(0, orig_occ_count))
    if orig_occ > 0:
        if occ_new < int(0.95 * orig_occ):
            return {"ok": False, "reason": "occ_shrunk_%d_vs_%d" % (occ_new, orig_occ)}
        if occ_new <= orig_occ:
            return {"ok": False, "reason": "no_new_occ_%d_vs_%d" % (occ_new, orig_occ)}
        if occ_new > orig_occ + max(6000, 4 * orig_occ):
            return {"ok": False, "reason": "occ_exploded_%d_vs_%d" % (occ_new, orig_occ)}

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

    def _call(self, op, args, timeout=30.0):
        with self._lock:
            if not self.alive():
                raise RuntimeError("self-map worker not alive")
            self._pconn.send((op, args))
            if not self._pconn.poll(timeout):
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

    def match_candidates(self, map_paths, scans_body, ekf_poses, min_inl=0.68, min_pts=24,
                         max_res_m=0.06, min_agree=3, timeout=45.0):
        """Off-GIL multi-orientation search + multi-scan consensus across saved candidate maps."""
        res_obj = self._call(
            "match",
            (list(map_paths), [np.asarray(s, dtype=np.float32) for s in scans_body],
             np.asarray(ekf_poses, dtype=np.float64), float(min_inl), int(min_pts),
             float(max_res_m), int(min_agree)),
            timeout=timeout,
        )
        if not res_obj.get("matched"):
            return res_obj, None
        g = _payload_to_grid(res_obj)
        return res_obj, g

    def extend_grid(self, old_pts_f32, new_pts_f32, poses_f64, res=0.05, min_hits=2,
                    save_path=None, orig_occ_count=0, rmax=11.5, old_origin=None, timeout=30.0):
        """Off-GIL online map extension + sanity checks + atomic save."""
        oo = np.asarray(old_origin, dtype=np.float64) if old_origin is not None else None
        res_obj = self._call(
            "extend",
            (np.asarray(old_pts_f32, dtype=np.float32), np.asarray(new_pts_f32, dtype=np.float32),
             np.asarray(poses_f64, dtype=np.float64) if poses_f64 is not None else np.zeros((0, 4)),
             float(res), int(min_hits), save_path, int(orig_occ_count), float(rmax), oo),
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
    if prev_filt is None or not math.isfinite(prev_filt) or dt is None or dt <= 0.0 or dt > 5.0:
        return x
    a = float(dt) / (float(tau) + float(dt))
    return float(prev_filt) + a * (x - float(prev_filt))


def eval_land_state(st, fcs, sup_, now_w=None):
    """-> (landing hold, belly ground gate, zero velocity).
    Hold = armed and (Land mode below 0.5 m, ground contact / landed below 0.5 m after airborne,
    or tipped-over crash on floor: airborne + HAGL < 0.25 m + tilt >= 28 deg as in log0 at 324.5 s).
    Parked (log146): hold stays on across disarm while HAGL < 0.25 m until lifted (>= 0.25 m)."""
    w = time.time() if now_w is None else float(now_w)
    stt = fcs.get("status") or {}
    lnd = fcs.get("land") or {}
    armed = stt.get("arming_state") == 2 and w - stt.get("_t", 0.0) < 3.0
    h = sup_.ekf_hagl if sup_.ekf_hagl_valid else float("nan")
    lifted = math.isfinite(h) and h >= 0.25          # missing height never ends a park
    on_floor = math.isfinite(h) and h < 0.25
    if not armed:
        st["airborne"] = False
        if st.get("hold_prev") and not lifted:
            st["parked"] = True
        if lifted:
            st["parked"] = False
        park = bool(st.get("parked"))
        st["hold_prev"] = park
        return park, False, park
    if lnd.get("landed") is False and w - lnd.get("_t", 0.0) < 3.0:
        st["airborne"] = True
        st["parked"] = False
    if lifted:
        st["parked"] = False
    low = math.isfinite(h) and h < 0.5
    landing = stt.get("nav_state") == 18          # AUTO_LAND
    touched = st.get("airborne", False) and bool(lnd.get("ground_contact") or lnd.get("landed"))
    # log0 (2026-12-14): after motor-2 loss impact in POSCTL, drone sat motionless on the floor at roll=-34.5 deg
    # (HAGL 0.11 m) for 5.7 s before disarm while holdover chased a >2 m EKF slide. Latch hold + zero-vel on impact.
    crashed = bool(st.get("airborne", False) and on_floor and getattr(sup_, "ekf_tilt_deg", 0.0) >= 28.0)
    parked = bool(st.get("parked"))
    hold = (low and (landing or touched)) or crashed or parked
    # armed again while parked: hold the position but no zero velocity (a take-off can start any moment)
    zero = hold and (touched or crashed) and on_floor
    st["hold_prev"] = hold
    return hold, (low and h < 0.35), zero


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
        self.state = "collecting"  # -> building -> ready / failed
        self.info = ""

    def add(self, t, L, ek):
        """L: (N, 2) levelled scan in the body-heading frame (FLU). ek: supervisor EKF tuple."""
        if self.state != "collecting" or ek is None or len(L) < 16:
            return False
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
                or inl < self.grow_min_inl or len(L) < 16:
            return False
        c, s_ = math.cos(pose_map[2]), math.sin(pose_map[2])
        self.all_pts.append(np.stack([c * L[:, 0] - s_ * L[:, 1] + pose_map[0],
                                      s_ * L[:, 0] + c * L[:, 1] + pose_map[1]], 1).astype(np.float32))
        self.poses.append((t, float(pose_map[0]), float(pose_map[1]), float(pose_map[2])))
        self.new_scans += 1
        if self.t_built is None:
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
                 probe_scans=4, probe_dt=0.4, min_inl=0.68, min_pts=24, max_res_m=0.06, min_agree=3,
                 extend_period_s=8.0, extend_min_scans=8, extend_min_novel_pts=40, max_search_attempts=2,
                 max_ext_scans=120, probe_min_hagl=0.75, probe_max_vz=0.30,
                 extend_min_inl=0.55, extend_min_lxy0=12.0):
        self.mode = str(mode)
        self.map_dir = str(map_dir or "")
        self.max_candidates = int(max_candidates)
        self.probe_scans = int(probe_scans)
        self.probe_dt = float(probe_dt)
        self.min_inl = float(min_inl)
        self.extend_min_inl = float(extend_min_inl)
        self.extend_min_lxy0 = float(extend_min_lxy0)
        self.min_pts = int(min_pts)
        self.max_res_m = float(max_res_m)
        self.min_agree = int(min_agree)
        self.extend_period_s = float(extend_period_s)
        self.extend_min_scans = int(extend_min_scans)
        self.extend_min_novel_pts = int(extend_min_novel_pts)
        self.max_search_attempts = int(max_search_attempts)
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
        self._last_probe_t = -1e18
        self._last_search_t = -1e18
        self._last_search_xy = None
        self._search_attempts = 0
        self.searching_bg = False
        self.map_to_ekf_hint = None  # (pose0_map, ekf0_map) for immediate local ICP lock after adopt

        # Online map extension state (only active in mode == "auto" once matched or freshly built)
        self._ext_pts = []
        self._ext_poses = []
        self._ext_novel_counts = []
        self._ext_scans = 0
        self._ext_novel_pts = 0
        self._last_extend_t = None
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

    def add_probe(self, t, L, ek):
        """Buffer well-spaced steady levelled lidar scans for off-GIL candidate matching."""
        if self.mode != "auto" or self.status != "searching" or self.searching_bg:
            return False
        if ek is None or len(L) < self.min_pts:
            return False
        # Skip low-altitude takeoff climb scans (furniture/floor clutter, log20 ta=0..2 s)
        if len(ek) >= 10 and math.isfinite(ek[9]) and float(ek[9]) < self.probe_min_hagl:
            return False
        if len(ek) >= 6 and math.isfinite(ek[5]) and abs(float(ek[5])) > self.probe_max_vz:
            return False
        tilt = math.degrees(math.hypot(ek[6], ek[7]))
        if tilt > 12.0:
            return False
        if (t - self._last_probe_t) < self.probe_dt:
            return False
        mx, my, myaw = float(ek[0]), -float(ek[1]), -float(ek[8])
        self._probes.append((float(t), np.asarray(L, dtype=np.float32), (mx, my, myaw)))
        if len(self._probes) > self.probe_scans:
            self._probes.pop(0)
        self._last_probe_t = float(t)
        return True

    def probe_ready(self, t):
        if self.mode != "auto" or self.status != "searching" or self.searching_bg:
            return False
        if not self.candidates or len(self._probes) < self.probe_scans:
            return False
        if self._search_attempts >= self.max_search_attempts:
            return False
        if self._search_attempts > 0:
            # Retry only after >= 10 s OR >= 1.5 m movement from the failed search spot
            p_now = self._probes[-1][2]
            moved = (math.hypot(p_now[0] - self._last_search_xy[0], p_now[1] - self._last_search_xy[1])
                     if self._last_search_xy is not None else 0.0)
            if (t - self._last_search_t) < 10.0 and moved < 1.5:
                return False
        return True

    def run_match(self, worker=None):
        """Run off-GIL candidate matching on buffered probe scans. Returns (matched, gmap, res_obj)."""
        if not self._probes or not self.candidates:
            self.status = "building"
            return False, None, {"matched": False, "candidates_checked": 0}
        scans = [p[1] for p in self._probes]
        ekfs = [p[2] for p in self._probes]
        t_ref = self._probes[-1][0]
        xy_ref = self._probes[-1][2][:2]
        self._search_attempts += 1
        self._last_search_t = t_ref
        self._last_search_xy = xy_ref
        try:
            if worker is not None and worker.alive():
                res_obj, g = worker.match_candidates(
                    self.candidates, scans, ekfs,
                    min_inl=self.min_inl, min_pts=self.min_pts,
                    max_res_m=self.max_res_m, min_agree=self.min_agree,
                )
            else:
                res_obj = _worker_match_candidates(
                    self.candidates, scans, ekfs,
                    min_inl=self.min_inl, min_pts=self.min_pts,
                    max_res_m=self.max_res_m, min_agree=self.min_agree,
                )
                g = _payload_to_grid(res_obj) if res_obj.get("matched") else None
        except Exception as e:  # noqa: BLE001
            self.info = "match error: %r" % e
            if self._search_attempts >= self.max_search_attempts:
                self.status = "building"
            return False, None, {"matched": False, "error": repr(e)}

        self.candidates_checked = max(self.candidates_checked, int(res_obj.get("candidates_checked", 0)))
        if res_obj.get("matched") and g is not None:
            self.active_map_path = str(res_obj["path"])
            self.active_map = os.path.basename(self.active_map_path)
            self.match_score = float(res_obj.get("match_score", 0.0))
            self._rmax = float(res_obj.get("rmax", 11.5))
            self.map_to_ekf_hint = (tuple(res_obj["pose0"]), tuple(res_obj["ekf0"]))
            self.status = "matched"
            self.info = "matched %s (inl %.2f, res %.1f cm, %d/%d scans, %.1f s)" % (
                self.active_map, self.match_score, 100.0 * float(res_obj.get("mean_res_m", 0.0)),
                int(res_obj.get("n_agree", 0)), len(scans), float(res_obj.get("elapsed", 0.0)))
            self._probes = []
            return True, g, res_obj

        # Clear stale probe scans on failure & advance _last_search_t by match elapsed time so
        # attempt #2 always collects fresh hover scans instead of immediately reusing failed climb scans (log20).
        self._probes = []
        self._last_search_t = t_ref + float(res_obj.get("elapsed", 0.0))
        if self._search_attempts >= self.max_search_attempts:
            self.status = "building"
            self.info = "no match in %d map(s) (%.1f s); building new map" % (
                self.candidates_checked, float(res_obj.get("elapsed", 0.0)))
        else:
            self.info = "no match yet (%d map(s), %.1f s); will retry or build" % (
                self.candidates_checked, float(res_obj.get("elapsed", 0.0)))
        return False, None, res_obj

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
        self.status = "ready"
        self.info = "built %s (%d occ)" % (self.active_map or "in-memory", int(gmap.occ.sum()))

    def record_fix(self, t, L, pose_map, prior_ekf, status, rank, inl, speed, tilt_deg, gmap, lxy=None):
        """Gate and buffer a strongly-locked rank-3 frontier scan for safe online map extension.
        Returns True when an off-GIL map update should be triggered."""
        if self.mode != "auto" or self.status not in ("matched", "ready") or self.updating_bg:
            return False
        if gmap is None or not self.active_map_path:
            return False
        # Strict pose-quality gate: allow frontier scans (inl >= extend_min_inl=0.55) with strong 2D
        # geometry (lxy0 >= 12) and tight EKF pose agreement (<= 0.20 m, <= 5 deg), so the map actually
        # grows into newly visited room sections instead of stalling at takeoff (log26).
        if status not in ("ok", "hover") or rank != 3 or inl < self.extend_min_inl or len(L) < self.min_pts:
            return False
        if lxy is not None:
            l0 = float(lxy[0])
            if not math.isfinite(l0) or l0 < self.extend_min_lxy0:
                return False
        if not (math.isfinite(speed) and speed <= 0.8 and math.isfinite(tilt_deg) and tilt_deg <= 10.0):
            return False
        if prior_ekf is not None:
            dxy = math.hypot(float(pose_map[0]) - float(prior_ekf[0]), float(pose_map[1]) - float(prior_ekf[1]))
            da = abs(wrap_pi(float(pose_map[2]) - float(prior_ekf[2])))
            if dxy > 0.20 or da > math.radians(5.0):
                return False
        c, s = math.cos(float(pose_map[2])), math.sin(float(pose_map[2]))
        W = np.empty((len(L), 2), dtype=np.float32)
        W[:, 0] = c * L[:, 0] - s * L[:, 1] + float(pose_map[0])
        W[:, 1] = s * L[:, 0] + c * L[:, 1] + float(pose_map[1])
        ok, d, _, _, _ = gmap.lookup(W.astype(np.float64))
        novel = int(np.sum((~ok) | (d > 0.15)))
        if novel <= 0:
            return False
        t_f = float(t)
        self._ext_pts.append(W)
        self._ext_poses.append((t_f, float(pose_map[0]), float(pose_map[1]), float(pose_map[2])))
        self._ext_novel_counts.append(novel)
        self._ext_novel_pts += novel
        # Bound RAM & pipe payload on 4 GB Jetson Nano: evict stale novel scans and cap total buffered scans
        max_age_s = max(2.0 * self.extend_period_s, 30.0)
        while self._ext_poses and (t_f - self._ext_poses[0][0]) > max_age_s:
            self._ext_pts.pop(0)
            self._ext_poses.pop(0)
            self._ext_novel_pts -= self._ext_novel_counts.pop(0)
        while len(self._ext_pts) > self.max_ext_scans:
            self._ext_pts.pop(0)
            self._ext_poses.pop(0)
            self._ext_novel_pts -= self._ext_novel_counts.pop(0)
        self._ext_scans = len(self._ext_pts)
        if self._last_extend_t is None:
            self._last_extend_t = t_f
        due_time = (t_f - self._last_extend_t) >= self.extend_period_s
        enough_novel = self._ext_novel_pts >= self.extend_min_novel_pts
        return bool(due_time and self._ext_scans >= self.extend_min_scans and enough_novel)

    def run_extend(self, t, gmap, worker=None):
        """Merge buffered novel scans into gmap off-GIL, run sanity checks, and save atomically."""
        if not self._ext_pts or gmap is None:
            return False, None, "nothing_to_extend"
        prev_status = self.status
        self.status = "updating"
        old_pts = _extract_grid_occ_points(gmap)
        orig_occ = int(gmap.occ.sum())
        new_pts = np.concatenate(self._ext_pts, axis=0)
        old_poses = (gmap.extra or {}).get("poses")
        new_poses = np.asarray(self._ext_poses, dtype=np.float64)
        if old_poses is not None and len(old_poses) > 0:
            op = np.asarray(old_poses, dtype=np.float64)
            if op.ndim == 2 and op.shape[1] == 4:
                all_poses = np.concatenate([op, new_poses], axis=0)
            else:
                all_poses = new_poses
        else:
            all_poses = new_poses
        # Cap saved pose history to <= 2000 rows so .npz stays compact
        if len(all_poses) > 2000:
            step = max(1, len(all_poses) // 2000)
            all_poses = all_poses[::step]
        try:
            if worker is not None and worker.alive():
                res_obj, g_new = worker.extend_grid(
                    old_pts, new_pts, all_poses, res=gmap.res, min_hits=2,
                    save_path=self.active_map_path, orig_occ_count=orig_occ, rmax=self._rmax,
                    old_origin=gmap.origin,
                )
            else:
                res_obj = _worker_extend_grid(
                    old_pts, new_pts, all_poses, res=gmap.res, min_hits=2,
                    save_path=self.active_map_path, orig_occ_count=orig_occ, rmax=self._rmax,
                    old_origin=gmap.origin,
                )
                g_new = _payload_to_grid(res_obj, poses_f64=all_poses) if res_obj.get("ok") else None
        except Exception as e:  # noqa: BLE001
            self.status = prev_status
            self.info = "update error: %r" % e
            self._ext_pts, self._ext_poses, self._ext_novel_counts = [], [], []
            self._ext_scans, self._ext_novel_pts = 0, 0
            self._last_extend_t = float(t)
            return False, None, repr(e)

        self._ext_pts, self._ext_poses, self._ext_novel_counts = [], [], []
        self._ext_scans, self._ext_novel_pts = 0, 0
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
            "info": self.info,
        }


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
                except OSError:
                    pass

    def close(self):
        self._closed = True
        self._ev.set()
        self._thr.join(timeout=2.0)
        try:
            self._f.close()
        except OSError:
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
        vio_feat_min=3,
        vio_feat_good=10,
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
        vio_gyro_yaw_err_deg=3.0,
        vio_vel_fallback=True,
        vio_vel_std=0.25,
        vio_vel_max_lead=0.55,
        ekf_phys_err_thr=0.38,
        ekf_suspect_hold_s=6.0,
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
        self.ekf_rst_prev = None
        self.ekf_rst_counts = {"xy": 0, "vxy": 0, "hdg": 0}
        self.last_xy_rst_t = None

        # RC sticks
        self.rc_t = None
        self.sticks_centred = True

        # Lidar map -> EKF NED rigid 2D transform: (tx, ty, dyaw)
        # Map pose (mx, my, myaw) in NWU/FLU converts to NED-handed (mx, -my, -myaw), then:
        #   p_ned = rot2(dyaw) @ [mx, -my] + [tx, ty]
        #   yaw_ned = wrap(-myaw + dyaw)
        self.map_to_ekf = None
        self.lidar_cand_init = None  # previous candidate fix waiting for 2-fix confirmation
        self.lidar_cand_relock = None
        self.lidar_lost = True
        self.lidar_rej = 0
        self.lidar_fix = None        # dict with t, x, y, yaw, rank, inl, n, ekf_vx, ekf_vy, ekf_yaw
        self.lidar_last_good_err = None  # (t, dx, dy, dyaw) for outlier check
        self.lidar_stats = {"ok": 0, "rej": 0, "low_rank": 0, "relocks": 0}

        # VIO state
        self.feats = {}              # "msckf"/"slam" -> (t, count)
        self.vio_sessions = 0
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
        self.vio_vel_buf = collections.deque(maxlen=60)   # [(stamp, px, py)] in NED for smoothed velocity
        self.vio_vel_hist = collections.deque(maxlen=60)  # [(stamp, vx_n, vy_e)] for F=ma comparison
        self.vio_vel_ned = None      # (stamp, vx_n, vy_e)
        self.vio_vel_tmid = None     # midpoint timestamp of differentiated vio_vel_ned (for tilt lag comp)
        self.vio_last_acc = 0.0
        self.ekf_vel_suspect_until = -1e18
        self._ekf_recover_since = None
        self.last_ekf_phys_err = None
        self.last_vio_phys_err = None
        self.ekf_poison_events = 0
        self.vio_vel_sent = 0

        # Supervisor publishing state
        self.active_source = "none"
        self._r2_using_vio = False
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

    def on_ekf_att(self, t, q_wxyz):
        roll, pitch, yaw = rpy_from_q_wxyz(*q_wxyz)
        if self.ekf_att_t is not None and self.ekf_yaw is not None:
            dt = t - self.ekf_att_t
            if 0.002 < dt < 0.5 and (self.gyro_t is None or t - self.gyro_t > 0.2):
                yr = wrap_pi(yaw - self.ekf_yaw) / dt
                self.ekf_yaw_rate = 0.3 * yr + 0.7 * self.ekf_yaw_rate
        self.ekf_att_t = t
        self.ekf_roll = roll
        self.ekf_pitch = pitch
        self.ekf_yaw = yaw
        self.ekf_tilt_deg = tilt_deg_from_q_wxyz(*q_wxyz)

    def on_ekf_gyro(self, t, d_yaw, yaw_rate=0.0):
        if self.gyro_t is not None:
            dt = t - self.gyro_t
            if 0.0 < dt < 0.5:
                self.gyro_yaw += float(d_yaw) - self.gyro_bias * dt
                self.ekf_yaw_rate = 0.3 * float(yaw_rate) + 0.7 * self.ekf_yaw_rate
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

    def on_ekf_lpos(self, t, x, y, z, vx, vy, vz, hagl=NAN, hagl_valid=False, xy_valid=True,
                    xy_rst=0, vxy_rst=0, hdg_rst=0):
        self.ekf_xy_valid = bool(xy_valid and math.isfinite(x) and math.isfinite(y))
        if hagl_valid and math.isfinite(hagl):
            self.ekf_hagl = float(hagl)
            self.ekf_hagl_valid = True
        elif math.isfinite(z):
            self.ekf_hagl = max(0.0, -float(z))
            self.ekf_hagl_valid = False
        if not self.ekf_xy_valid:
            return
        if self.ekf_rst_prev is not None:
            if xy_rst != self.ekf_rst_prev[0]:
                self.ekf_rst_counts["xy"] += (xy_rst - self.ekf_rst_prev[0]) & 0xFF
                self.last_xy_rst_t = t
            if vxy_rst != self.ekf_rst_prev[1]:
                self.ekf_rst_counts["vxy"] += (vxy_rst - self.ekf_rst_prev[1]) & 0xFF
            if hdg_rst != self.ekf_rst_prev[2]:
                self.ekf_rst_counts["hdg"] += (hdg_rst - self.ekf_rst_prev[2]) & 0xFF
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

    def on_rc(self, t, roll, pitch, yaw, throttle=0.0):
        self.rc_t = t
        self.sticks_centred = (math.hypot(roll, pitch) < self.stick_dz and abs(yaw) < self.stick_dz)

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
        # binary search
        lo, hi = 0, len(bl) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if bl[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        b0, b1 = bl[lo], bl[hi]
        f = (t - b0[0]) / max(b1[0] - b0[0], 1e-6)
        out = [b0[k] + f * (b1[k] - b0[k]) for k in range(1, 11)]
        for k in (6, 7, 8):  # roll, pitch, yaw
            d = wrap_pi(b1[k + 1] - b0[k + 1])
            out[k] = wrap_pi(b0[k + 1] + f * d)
        return tuple(out)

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
            ex_p += self.lidar_last_good_err[1]
            ey_p += self.lidar_last_good_err[2]
            eyaw_p = wrap_pi(eyaw_p + self.lidar_last_good_err[3])
        # Inverse of p_ned = rot2(dyaw) @ [mx, -my] + [tx, ty], yaw_ned = -myaw + dyaw
        rx, ry = rot2_xy(-dyaw, ex_p - tx, ey_p - ty)
        mx, my = rx, -ry
        myaw = wrap_pi(-(eyaw_p - dyaw))
        need_search = bool(self.lidar_lost or gap or self.lidar_search_next)
        return np.array([mx, my, myaw], float), need_search, ek

    # ---- Lidar scan-to-map input ----

    def _map_pose_to_ned(self, pose_map):
        tx, ty, dyaw = self.map_to_ekf
        nx, ny = rot2_xy(dyaw, float(pose_map[0]), -float(pose_map[1]))
        return nx + tx, ny + ty, wrap_pi(-float(pose_map[2]) + dyaw)

    def on_lidar_fix(self, t_scan, pose_map, rank, inl, n_pts, now=None, u_perp=None, lxy=None, thr=None):
        """Process a scan-to-map ICP result (rank 3 full, or rank 2 corridor normal u_perp). Returns status."""
        if not self.allow_lidar:
            return "disabled"
        ek = self.ekf_at(t_scan)
        if ek is None:
            return "no_ekf"
        allow_r2 = (
            self.map_to_ekf is not None
            and not self.lidar_lost
            and rank == 2
            and u_perp is not None
        )
        if pose_map is None or (rank < 3 and not allow_r2) or inl < self.lidar_min_inl or n_pts < self.lidar_min_pts:
            if pose_map is not None and rank < 3:
                self.lidar_stats["low_rank"] += 1
            else:
                self.lidar_stats["rej"] += 1
            self.lidar_rej += 1
            if pose_map is None or rank == 3:
                self.lidar_search_next = True
            if self.lidar_rej >= self.lidar_rej_lost:
                self.lidar_lost = True
                self.lidar_cand_relock = None
            return "low_rank" if (pose_map is not None and rank < 3) else "bad_fix"

        mx, my, myaw = float(pose_map[0]), float(pose_map[1]), float(pose_map[2])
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
                    self.lidar_search_next = False
                    lx, ly, lyaw = self._map_pose_to_ned((mx, my, myaw))
                    self.lidar_fix = {
                        "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
                        "rank": int(rank), "inl": float(inl), "n": int(n_pts),
                        "ekf_x": ex, "ekf_y": ey, "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
                        "gyaw": self.gyro_yaw_at(t_scan), "xy_rst": self.ekf_rst_counts["xy"],
                        "u_ned": None,
                    }
                    self.lidar_last_good_err = (t_scan, lx - ex, ly - ey, wrap_pi(lyaw - eyaw))
                    self.lidar_stats["ok"] += 1
                    return "init"
            self.lidar_cand_init = cand
            return "init_wait"

        lx, ly, lyaw = self._map_pose_to_ned((mx, my, myaw))
        err_x, err_y, err_yaw = lx - ex, ly - ey, wrap_pi(lyaw - eyaw)
        u_ned = None
        if rank == 2 and u_perp is not None:
            unx, uny = rot2_xy(self.map_to_ekf[2], float(u_perp[0]), -float(u_perp[1]))
            un = math.hypot(unx, uny)
            if un > 1e-6:
                u_ned = (unx / un, uny / un)
                # Along-corridor error is unobservable on rank-2: evaluate outlier gate only across u_ned
                if self.lidar_last_good_err is not None:
                    prev_ex, prev_ey = self.lidar_last_good_err[1], self.lidar_last_good_err[2]
                    c_now = u_ned[0] * err_x + u_ned[1] * err_y
                    c_prev = u_ned[0] * prev_ex + u_ned[1] * prev_ey
                    err_x = prev_ex + u_ned[0] * (c_now - c_prev)
                    err_y = prev_ey + u_ned[1] * (c_now - c_prev)

        # Relocking after a loss or long gap: require 2 consecutive consistent rank-3 fixes
        if self.lidar_lost or (self.lidar_last_good_err is not None and t_scan - self.lidar_last_good_err[0] > self.lidar_relock_gap_s):
            if rank < 3:
                self.lidar_stats["low_rank"] += 1
                return "low_rank"
            if n_pts < self.lidar_relock_min_pts or inl < max(self.lidar_min_inl, self.lidar_relock_min_inl):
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
            if self.lidar_cand_relock is not None and 0.0 < t_scan - self.lidar_cand_relock[0] < 1.5:
                dxy = math.hypot(err_x - self.lidar_cand_relock[1], err_y - self.lidar_cand_relock[2])
                da = abs(wrap_pi(err_yaw - self.lidar_cand_relock[3]))
                if dxy < self.lidar_relock_max_dxy and da < self.lidar_relock_max_da:
                    self.lidar_lost = False
                    self.lidar_rej = 0
                    self.lidar_cand_relock = None
                    self.lidar_search_next = False
                    self.lidar_fix = {
                        "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
                        "rank": int(rank), "inl": float(inl), "n": int(n_pts),
                        "ekf_x": ex, "ekf_y": ey, "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
                        "gyaw": self.gyro_yaw_at(t_scan), "xy_rst": self.ekf_rst_counts["xy"],
                        "u_ned": None,
                    }
                    self.lidar_last_good_err = (t_scan, err_x, err_y, err_yaw)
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
                return "outlier"

        self.lidar_rej = 0
        self.lidar_search_next = False
        self.lidar_fix = {
            "t": t_scan, "x": lx, "y": ly, "yaw": lyaw,
            "rank": int(rank), "inl": float(inl), "n": int(n_pts),
            "ekf_x": ex, "ekf_y": ey, "ekf_vx": ek[3], "ekf_vy": ek[4], "ekf_yaw": eyaw,
            "gyaw": self.gyro_yaw_at(t_scan), "xy_rst": self.ekf_rst_counts["xy"],
            "u_ned": u_ned,
        }
        self.lidar_last_good_err = (t_scan, err_x, err_y, err_yaw)
        self.lidar_stats["ok"] += 1
        return "ok"

    # ---- VIO input ----

    def on_features(self, kind, count, now):
        self.feats[kind] = (now, int(count))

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
            elif old_al_yaw is not None and abs(wrap_pi(new_al_yaw - old_al_yaw)) > math.radians(2.0):
                # NED velocity history was rotated by old vio_R_al; clear to avoid a 1 s F=ma transient
                self.vio_vel_hist.clear()
                self.last_vio_phys_err = None
        return True

    def ekf_tilt_dv(self, t0, t1, min_span=0.28):
        """Integrate tilt-predicted NED velocity change over [t0, t1] from ekf_buf while airborne.
        Returns (dvx_tilt_nodrag, dvy_tilt_nodrag, dvx_ekf, dvy_ekf, vmx_ekf, vmy_ekf, span) or None."""
        bl = self.ekf_buf
        if len(bl) < 2:
            return None
        pad = min(0.05, max(0.015, 0.2 * max(0.0, t1 - t0)))
        pts = [b for b in bl if t0 - pad <= b[0] <= t1 + pad]
        min_pts = 4 if min_span >= 0.20 else 2
        if len(pts) < min_pts:
            return None
        span = pts[-1][0] - pts[0][0]
        if span < min_span:
            return None
        # Only valid while airborne and at moderate tilts (on the floor tilt does not accelerate the drone)
        if pts[0][10] < 0.30 or pts[-1][10] < 0.30:
            return None
        dvx_t = 0.0
        dvy_t = 0.0
        prev_ax = None
        prev_ay = None
        prev_t = None
        for b in pts:
            bt, _, _, _, _, _, _, r, p, y, h = b
            if h < 0.25 or abs(r) > 0.70 or abs(p) > 0.70:
                return None
            ax_b = -9.81 * math.tan(p)
            ay_b = 9.81 * math.tan(r)
            cy, sy = math.cos(y), math.sin(y)
            ax_n = cy * ax_b - sy * ay_b
            ay_n = sy * ax_b + cy * ay_b
            if prev_t is not None:
                dt_s = bt - prev_t
                if dt_s > 0.0:
                    dvx_t += 0.5 * (prev_ax + ax_n) * dt_s
                    dvy_t += 0.5 * (prev_ay + ay_n) * dt_s
            prev_ax, prev_ay, prev_t = ax_n, ay_n, bt
        dvx_e = pts[-1][4] - pts[0][4]
        dvy_e = pts[-1][5] - pts[0][5]
        vmx_e = 0.5 * (pts[0][4] + pts[-1][4])
        vmy_e = 0.5 * (pts[0][5] + pts[-1][5])
        return (dvx_t, dvy_t, dvx_e, dvy_e, vmx_e, vmy_e, span)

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

    def _check_ekf_poison(self, stamp, vx_n, vy_e, ek):
        """Evaluate F=ma tilt-physics consistency for EKF2 and VIO over ~1.0 s.
        Returns (ekf_suspect, ekf_phys_err, vio_phys_err)."""
        if self.ekf_phys_err_thr <= 0.0:
            return False, None, None
        ekf_phys_err = None
        vio_phys_err = None
        res = self.ekf_tilt_dv(stamp - 1.0, stamp)
        if res is not None:
            dvx_t, dvy_t, dvx_e, dvy_e, vmx_e, vmy_e, span = res
            ekf_phys_err = math.hypot(dvx_e - (dvx_t - 0.15 * vmx_e * span),
                                      dvy_e - (dvy_t - 0.15 * vmy_e * span))
            self.last_ekf_phys_err = ekf_phys_err
            if ekf_phys_err > self.ekf_phys_err_thr:
                if stamp >= self.ekf_vel_suspect_until:
                    self.ekf_poison_events += 1
                self.ekf_vel_suspect_until = max(self.ekf_vel_suspect_until, stamp + self.ekf_suspect_hold_s)
                self._ekf_recover_since = None
        if vx_n is not None and len(self.vio_vel_hist) >= 2:
            v0 = None
            for e in self.vio_vel_hist:
                dt_h = stamp - e[0]
                if 0.30 <= dt_h <= 1.25:
                    if v0 is None or abs(dt_h - 1.0) < abs((stamp - v0[0]) - 1.0):
                        v0 = e
            if v0 is not None:
                res_v = self.ekf_tilt_dv(v0[0], stamp)
                if res_v is not None:
                    dvx_t, dvy_t, _, _, _, _, span_v = res_v
                    vmx_v = 0.5 * (v0[1] + vx_n)
                    vmy_v = 0.5 * (v0[2] + vy_e)
                    vio_phys_err = math.hypot((vx_n - v0[1]) - (dvx_t - 0.15 * vmx_v * span_v),
                                              (vy_e - v0[2]) - (dvy_t - 0.15 * vmy_v * span_v))
                    self.last_vio_phys_err = vio_phys_err
        # Early clear suspect latch once EKF obeys F=ma and agrees with VIO velocity for 0.5 s
        if (stamp < self.ekf_vel_suspect_until and ek is not None and vx_n is not None
                and ekf_phys_err is not None and ekf_phys_err < 0.22):
            if math.hypot(vx_n - ek[3], vy_e - ek[4]) < 0.20:
                if self._ekf_recover_since is None:
                    self._ekf_recover_since = stamp
                elif stamp - self._ekf_recover_since >= 0.5:
                    self.ekf_vel_suspect_until = -1e18
                    self._ekf_recover_since = None
            else:
                self._ekf_recover_since = None
        return (stamp < self.ekf_vel_suspect_until), ekf_phys_err, vio_phys_err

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
        if now - vs["stamp"] > 0.35 or self.vio_vel_ned is None:
            return None
        if len(self.vio_vel_buf) < 3 or (self.vio_vel_buf[-1][0] - self.vio_vel_buf[0][0]) < 0.12:
            return None
        if self.feats:
            fresh = [c for (t, c) in self.feats.values() if now - t < 1.0]
            if sum(fresh) < self.vio_feat_good:
                return None
        v_stamp, vx_n, vy_e = self.vio_vel_ned
        if now - v_stamp > 0.35 or self.vio_last_acc > 15.0:
            return None
        # Cancel OpenVINS + finite-diff midpoint lag (~150-250 ms in log26) using pure attitude tilt F=ma
        # (uses only roll/pitch/yaw, NEVER EKF velocity, so stays 100% immune to EKF flow poisoning).
        t_mid = self.vio_vel_tmid if self.vio_vel_tmid is not None else v_stamp
        lag_s = now - t_mid
        if 0.05 <= lag_s <= 0.45:
            res_lag = self.ekf_tilt_dv(t_mid, now, min_span=0.04)
            if res_lag is not None:
                dvx_t, dvy_t, _, _, _, _, span_l = res_lag
                sc_l = min(1.2, lag_s / max(span_l, 1e-3))
                dvx_p = max(-0.35, min(0.35, (dvx_t - 0.15 * vx_n * span_l) * sc_l))
                dvy_p = max(-0.35, min(0.35, (dvy_t - 0.15 * vy_e * span_l) * sc_l))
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
        sd = self.vio_vel_std + 0.12 * spd
        diff = math.hypot(vf - ef, vr - er)
        max_lead = self.vio_vel_max_lead
        if diff > max_lead:
            ekf_suspect = (now < self.ekf_vel_suspect_until)
            vio_phys_ok = (self.last_vio_phys_err is None or self.last_vio_phys_err <= 0.40)
            if ekf_suspect and vio_phys_ok:
                # Clamp velocity lead inside PX4 EKF2_EVV_GATE so EKF pulls back smoothly without a reset kick
                sc = max_lead / diff
                vf = ef + (vf - ef) * sc
                vr = er + (vr - er) * sc
            else:
                return None
        self.vio_vel_sent += 1
        return ([vf, vr, ed], [sd * sd, sd * sd, 100.0])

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
                sig = math.sqrt(max(cov[0], cov[7], cov[14], 0.0))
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
        if prealigned_ned:
            p_L = [float(p[0]), float(p[1]), float(p[2])]
            R_BL = mat_from_quat(*q_xyzw)
        else:
            p_L, R_BL = ov_to_frd(p, q_xyzw)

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
                # Compare step against EKF motion over same dt (skip when EKF velocity itself is suspect)
                if ek is not None and ek_prev is not None and not ekf_suspect_now:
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
                if not self.vio_vel_hist or stamp - self.vio_vel_hist[-1][0] >= 0.04:
                    self.vio_vel_hist.append((stamp, vio_vel[0], vio_vel[1]))
        else:
            self.vio_vel_buf.clear()
            self.vio_vel_hist.clear()
            self.vio_vel_ned = None
            self.vio_vel_tmid = None
            self.last_vio_phys_err = None

        ekf_suspect, ekf_phys_err, vio_phys_err = self._check_ekf_poison(
            stamp, vio_vel[0] if vio_vel is not None else None,
            vio_vel[1] if vio_vel is not None else None, ek,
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
                    rel_ekf_worse = (
                        self.ekf_phys_err_thr > 0.0
                        and ekf_phys_err is not None and vio_phys_err is not None
                        and ekf_phys_err > min(0.24, self.ekf_phys_err_thr)
                        and vio_phys_err <= 0.22
                        and ekf_phys_err >= vio_phys_err + 0.15
                    )
                    if rel_ekf_worse:
                        if stamp >= self.ekf_vel_suspect_until:
                            self.ekf_poison_events += 1
                        self.ekf_vel_suspect_until = max(self.ekf_vel_suspect_until, stamp + self.ekf_suspect_hold_s)
                        self._ekf_recover_since = None
                        ekf_suspect = True
                    vio_phys_ok = (
                        ekf_suspect and feats_ok and (not self.vio_q_low) and q >= self.vio_q_recover
                        and vio_vel is not None and vio_phys_err is not None and vio_phys_err <= 0.35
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
        if (not self.ekf_xy_valid or self.ekf_pos is None or self.ekf_lpos_t is None
                or self.ekf_yaw is None or self.ekf_att_t is None):
            self.active_source = "none"
            self._r2_using_vio = False
            self.hover_hold = False
            self.hover_since = None
            self._prev_hover_calm = False
            self._log_none(now)
            return None
        if now - self.ekf_lpos_t > self.stale_s or now - self.ekf_att_t > self.stale_s:
            self.active_source = "none"
            self._r2_using_vio = False
            self.hover_hold = False
            self.hover_since = None
            self._prev_hover_calm = False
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
            and -0.10 <= now - vs["stamp"] <= self.stale_s
        )
        vio_r2_fresh = vio_fresh

        lf = self.lidar_fix
        lidar_age = (now - lf["t"]) if lf is not None else 1e9
        lidar_in_grace = (
            self.active_source == "lidar"
            and self.lidar_drop_grace_s > 0.0
            and lf is not None
            and lf["rank"] == 3
            and self.lidar_stale_s < lidar_age <= self.lidar_stale_s + self.lidar_drop_grace_s
        )
        lidar_fresh = (
            self.allow_lidar
            and not self.lidar_lost
            and lf is not None
            and (lf["rank"] == 3 or (lf["rank"] == 2 and lf.get("u_ned") is not None))
            and lf["inl"] >= self.lidar_min_inl
            and lf["n"] >= self.lidar_min_pts
            and ((-0.10 <= lidar_age <= self.lidar_stale_s) or lidar_in_grace)
        )
        if lidar_fresh:
            dt_prop = max(0.0, min(lidar_age, 0.35))
            d_ex = self.ekf_pos[0] - lf["ekf_x"]
            d_ey = self.ekf_pos[1] - lf["ekf_y"]
            no_xy_rst = (
                (self.last_xy_rst_t is None or self.last_xy_rst_t <= lf["t"])
                and self.ekf_rst_counts["xy"] == lf.get("xy_rst", self.ekf_rst_counts["xy"])
            )
            if lidar_in_grace and not (no_xy_rst and math.hypot(d_ex, d_ey) <= 0.8):
                lidar_fresh = False
                lidar_in_grace = False
        if lidar_fresh:
            if no_xy_rst and math.hypot(d_ex, d_ey) <= 0.8 and lidar_age <= self.lidar_stale_s + self.lidar_drop_grace_s:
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
            t_sample = max(now, self.last_pub_stamp + 0.05)
            pred_yaw = self._gyro_pred_yaw(t_sample)
            if pred_yaw is not None:
                dy_g = wrap_pi(ref_yaw - pred_yaw)
                lim_g = math.radians(0.8)
                if abs(dy_g) > lim_g:
                    ref_yaw = wrap_pi(pred_yaw + math.copysign(lim_g, dy_g))
            cand_source = "vio"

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
            t_sample = max(now, self.last_pub_stamp + 0.05)
            cand_source = "land"

        if vel_aiding_ok:
            self._last_vel_aid_t = now
        vel_aid_recent = bool(vel_aiding_ok or (now - self._last_vel_aid_t) <= 1.0)
        eff_holdover_s = self.holdover_vel_s if (vel_aid_recent and self.holdover_s > 0.0) else self.holdover_s
        if cand_source != "none":
            self.last_good_source_t = now
        elif (
            eff_holdover_s > 0.0
            and self.last_good_source_t is not None
            and 0.0 < now - self.last_good_source_t <= eff_holdover_s
            and self.last_pub_xy is not None
            and self.last_ekf_xy is not None
        ):
            # Short-outage EKF-propagated continuity at inflated variance (pos_std=1.5 m, q=55):
            # prevents PX4 ev_control.cpp:102 from stopping EV after 400 ms and triggering a hard
            # startEvPosFusion() xy_reset_counter++ step (22 resets in log85) on brief VIO/lidar gaps.
            p_ekf_xy = [self.ekf_pos[0], self.ekf_pos[1]]
            ekf_yaw_ref = self.ekf_yaw
            prev_ix = self.last_pub_xy[0] - self.last_ekf_xy[0]
            prev_iy = self.last_pub_xy[1] - self.last_ekf_xy[1]
            prev_iyaw = wrap_pi(self.last_pub_yaw - self.last_ekf_yaw)
            ref_xy = [p_ekf_xy[0] + 0.85 * prev_ix, p_ekf_xy[1] + 0.85 * prev_iy]
            ref_yaw = wrap_pi(ekf_yaw_ref + 0.85 * prev_iyaw)
            t_sample = max(now, self.last_pub_stamp + 0.05)
            cand_source = "holdover"

        if cand_source == "none":
            self.active_source = "none"
            self._r2_using_vio = False
            self.hover_hold = False
            self.hover_since = None
            self._prev_hover_calm = False
            self._log_none(now)
            return None

        # Ensure strictly increasing timestamp_sample (PX4 drops samples < _min_obs_interval_us apart)
        if t_sample <= self.last_pub_stamp + 0.04:
            if cand_source in ("lidar", "lidar_r2", "holdover", "land"):
                t_sample = max(now, self.last_pub_stamp + 0.05)
            else:
                return None

        # 2. Source transitions / outage recovery -> re-anchor with zero step
        gap = (self.last_pub_t is None) or (now - self.last_pub_t > 0.35)
        r2_vio_toggle = (cand_source == "lidar_r2" and self.active_source == "lidar_r2"
                         and self._r2_using_vio != bool(vio_r2_fresh))
        c_norm = math.hypot(self.corr_xy[0], self.corr_xy[1])
        speed_xy_now = math.hypot(self.ekf_vel[0], self.ekf_vel[1])
        # Hands-off hover (manual/hold modes only, not OFFBOARD/MISSION/RTL):
        # live RC sticks centred & low horizontal speed -> suppress corr_xy rubber-band drift
        # (log19 t=121..134 s: draining 0.50 m relock corr_xy + 0.25 m open lead at 0.36 m/s pulled drone ~75 cm).
        hover_calm = (
            not self.auto_nav
            and self.rc_t is not None
            and (now - self.rc_t) <= 1.0
            and self.sticks_centred
            and speed_xy_now < 0.15
        )
        if cand_source in ("lidar", "lidar_r2"):
            v_eff = min(self.v_nudge_max, self.v_nudge + self.v_nudge_gain * c_norm)
        elif cand_source == "land":
            v_eff = self.land_v
        elif cand_source == "vio":
            v_vio_max = min(self.v_nudge_max, 0.25)
            v_eff = min(v_vio_max, self.v_nudge + 0.5 * self.v_nudge_gain * c_norm) if not hover_calm else self.v_nudge
        else:
            v_eff = self.v_nudge
        v_corr = min(v_eff, self.v_corr_hover) if (hover_calm and cand_source in ("lidar", "lidar_r2", "vio")) else v_eff
        hover_calm_entered = False
        if cand_source == "holdover":
            self.corr_xy = [0.0, 0.0]
            self.corr_yaw = 0.0
            self.active_source = "holdover"
            self._r2_using_vio = False
            self._prev_hover_calm = False
            dt = 0.0
        elif cand_source != self.active_source or gap or r2_vio_toggle:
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
                vs = self.vio_state
                if "p_L" in vs and "R_BL" in vs:
                    self._align_vio(
                        vs["p_L"], vs["R_BL"], vs["stamp"], now,
                        target_xy=[anchor_xy[0] - vio_prop[0], anchor_xy[1] - vio_prop[1]],
                        target_yaw=wrap_pi(anchor_yaw - vio_prop[2]),
                        clear_vel=False,
                    )
                    ref_xy = list(anchor_xy)
                    ref_yaw = anchor_yaw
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
                    and cand_source in ("lidar", "lidar_r2", "vio")
                    and c_norm > 0.05 and self.last_pub_xy is not None):
                # Pilot just came to a hands-off hover while an unpaid relock corr_xy was still draining:
                # fold any open innovation (pub - ekf) back into corr_xy so EKF stops pulling the drone sideways.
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
        pub_xy = [ref_xy[0] - self.corr_xy[0], ref_xy[1] - self.corr_xy[1]]
        pub_yaw = wrap_pi(ref_yaw - self.corr_yaw)

        # 3. Safety rate-limit on innovation relative to EKF (prevents any sub-threshold glitch step)
        if not gap and not hover_calm_entered and dt > 0.0 and self.last_pub_xy is not None and self.last_ekf_xy is not None:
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
            hover_jump = bool(hover_calm and cand_source in ("lidar", "lidar_r2", "vio") and pub_step > 0.12)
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

            ey_now = wrap_pi(pub_yaw - ekf_yaw_ref)
            ey_prev = wrap_pi(self.last_pub_yaw - self.last_ekf_yaw)
            dey = wrap_pi(ey_now - ey_prev)
            max_ystep = self.yaw_nudge * dt
            if abs(dey) > max_ystep:
                if not (abs(ey_now) <= abs(ey_prev) and ey_now * ey_prev >= 0.0):
                    ey_now = wrap_pi(ey_prev + math.copysign(max_ystep, dey))
                    pub_yaw = wrap_pi(ekf_yaw_ref + ey_now)
                    self.corr_yaw = wrap_pi(ref_yaw - pub_yaw)

        # 4. Cap maximum lead ahead of EKF so EKF2 innovation gate never rejects/resets
        e_x = pub_xy[0] - p_ekf_xy[0]
        e_y = pub_xy[1] - p_ekf_xy[1]
        e_norm = math.hypot(e_x, e_y)
        max_lead = self.land_max_lead if cand_source == "land" else self.max_lead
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
            pos_std, yaw_std = self.pos_std_hover, self.yaw_std_hover
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        elif self.active_source == "lidar":
            if lidar_in_grace:
                pos_std = max(self.pos_std_lidar, 0.35)
            elif (lf is not None and lf["inl"] >= 0.85 and lf["n"] >= 60
                    and (abs(self.ekf_yaw_rate) < math.radians(15.0) or self.gyro_t is not None)):
                pos_std = min(self.pos_std_lidar, 0.16)
            elif lf is not None and lf["inl"] >= 0.80 and lf["n"] >= 45 and abs(self.ekf_yaw_rate) < math.radians(15.0):
                pos_std = min(self.pos_std_lidar, 0.18)
            elif lf is not None and lf["inl"] >= 0.75 and lf["n"] >= 36:
                pos_std = min(self.pos_std_lidar, 0.20)
            else:
                pos_std = self.pos_std_lidar
            yaw_std = self.yaw_std_lidar
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        elif self.active_source == "lidar_r2":
            std_c = min(self.pos_std_lidar, 0.20) if (lf is not None and lf["inl"] >= 0.75 and lf["n"] >= 36) else self.pos_std_lidar
            std_u = min(self.pos_std_vio, self.pos_std_r2_vio) if self._r2_using_vio else self.pos_std_r2_unconstrained
            unx, uny = self._last_r2_uned
            pos_var_xy = [(unx * std_c) ** 2 + (uny * std_u) ** 2,
                          (uny * std_c) ** 2 + (unx * std_u) ** 2]
            pos_std = math.sqrt(0.5 * (pos_var_xy[0] + pos_var_xy[1]))
            yaw_std = self.yaw_std_lidar
        elif self.active_source == "holdover":
            pos_std, yaw_std = self.pos_std_holdover, self.yaw_std_holdover
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        elif self.active_source == "land":
            pos_std, yaw_std = self.pos_std_land, self.yaw_std_holdover   # yaw = the EKF's own: no pull
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        else:
            pos_std, yaw_std = self.pos_std_vio, self.yaw_std_vio
            pos_var_xy = [pos_std * pos_std, pos_std * pos_std]
        qual = 55 if self.active_source == "holdover" else 100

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


def _should_lidar_search(need_search, fix, local_relock_ok, min_inl, min_pts):
    """Return True only when local ICP needs a wider grid search.
    When already locked (not need_search), never burn CPU or risk corridor-alias hijacking on a
    wide search while local ICP already holds a valid rank-3 lock (log26 ran 139 locked searches,
    burning 52% of 1 Nano core and walking +0.64 m onto a corridor alias)."""
    if need_search:
        return not local_relock_ok
    if fix is None or fix.get("rank", 0) < 3:
        return True
    if fix.get("inl", 0.0) < min_inl or fix.get("n", 0) < min_pts:
        return True
    return False


def _accept_search_fix(need_search, fix, fix_s, prior_ekf, min_inl):
    """Decide whether a grid-search ICP fix should replace the local ICP fix.
    When locked (not need_search), guard against false corridor aliases regardless of whether local ICP
    returned rank-3, rank-2, or None by requiring fix_s to stay within 0.35 m and 8 deg of prior_ekf
    (plus >= +0.08 inl when local ICP already has a valid rank-3 lock)."""
    if fix_s is None:
        return False
    if not need_search:
        ps = fix_s["pose"]
        dxy = math.hypot(float(ps[0]) - float(prior_ekf[0]), float(ps[1]) - float(prior_ekf[1]))
        da = abs(wrap_pi(float(ps[2]) - float(prior_ekf[2])))
        if dxy > 0.35 or da > math.radians(8.0):
            return False
        if (fix is not None and fix.get("rank", 0) == 3
                and fix.get("inl", 0.0) >= min_inl
                and fix_s.get("inl", 0.0) < fix.get("inl", 0.0) + 0.08):
            return False
    if fix is None:
        return True
    return (fix_s.get("rank", 0), fix_s.get("inl", 0.0)) > (fix.get("rank", 0), fix.get("inl", 0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lidar-map", default=None,
                    help="scan_loc.py GridMap .npz, 'auto' (default: auto-match/build/extend in --map-dir), or 'none' (self-map only)")
    ap.add_argument("--map-dir", default="",
                    help="directory of saved *.npz maps for --lidar-map auto (default: /data if present else dirname(--log))")
    ap.add_argument("--auto-map-max-candidates", type=int, default=5,
                    help="max saved *.npz maps checked in --lidar-map auto (newest first)")
    ap.add_argument("--map-init", type=float, nargs=3, default=None,
                    help="initial map pose x y yaw_deg (default: poses[0] in map or 0 0 0)")
    ap.add_argument("--lidar-mount", type=float, nargs=3, default=[0.0, 0.0, 0.23],
                    help="lidar position in body FLU frame, m")
    ap.add_argument("--lidar-yaw", type=float, default=0.0, help="deg, lidar 0 mark from nose, CCW")
    ap.add_argument("--lidar-min-height", type=float, default=0.35, help="m: ignore scans below this HAGL")
    ap.add_argument("--lidar-min-pts", type=int, default=24)
    ap.add_argument("--lidar-relock-min-pts", type=int, default=None,
                    help="min matched points for lidar init/relock (default max(lidar-min-pts, 26))")
    ap.add_argument("--lidar-rmax", type=float, default=None,
                    help="m, max lidar range for ICP (default: match map's rmax)")
    ap.add_argument("--lidar-min-inl", type=float, default=0.50)
    ap.add_argument("--lidar-max-dyaw", type=float, default=3.0, help="deg, max single-scan lidar yaw slip vs gyro")
    ap.add_argument("--lidar-max-dyaw-rate", type=float, default=4.0, help="deg/s, max lidar yaw slip rate vs gyro")
    ap.add_argument("--search-xy", type=float, default=0.6)
    ap.add_argument("--search-yaw", type=float, default=6.0)
    ap.add_argument("--no-lidar", action="store_true")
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
    ap.add_argument("--feat-min", type=int, default=3)
    ap.add_argument("--feat-good", type=int, default=10,
                    help="feature count for q=100 (10: n=8 steady hover SLAM -> q=71 >= q_recover; n<=6 -> q<=42)")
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
    a = ap.parse_args()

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
    if not a.no_lidar and (manual_map_path or auto_mode == "auto" or a.self_map > 0):
        from scan_loc import GridMap, icp, level_scan, map_rmax, search
    if not manual_map_path and not a.no_lidar and a.self_map > 0:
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

    lidar_enabled = (not a.no_lidar) and (gmap is not None or self_map is not None or auto_mode == "auto")
    log_f = None
    lidar_log = None
    scan_log = None
    if a.log:
        os.makedirs(a.log, exist_ok=True)
        ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        lpath = os.path.join(a.log, "pos_supervisor_%s.csv" % ts_tag)
        log_f = AsyncLogWriter(lpath, PositionSupervisor.LOG_HEADER)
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
        allow_vio=not a.no_vio,
        allow_lidar=lidar_enabled,
        log=log_f,
    )

    rclpy.init()
    node = rclpy.create_node("pos_supervisor", parameter_overrides=[Parameter("use_sim_time", value=a.sim)])
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = node.create_publisher(VehicleOdometry, "/fmu/in/vehicle_visual_odometry", qos)
    poll = PolledSubs(node) if (a.poll_hz > 0 and not a.sim) else None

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
                         ground_gate=a.belly_ground_gate, log_path=blog)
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
    st_gyro = {"prev_tss": None, "dpsi": 0.0, "has_dpsi": False, "last_flush": -1e9}
    fcs = {}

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
        roll, pitch, _ = rpy_from_q_wxyz(*q_wxyz)
        st["rp"] = (roll, pitch)
        if belly is not None:
            with lock:
                belly.on_att(n, q_wxyz)
                belly.on_gyro(n, _gx, gy, gz)

        psi_dot = 0.0
        prev_tss = st_gyro["prev_tss"]
        st_gyro["prev_tss"] = tss
        if prev_tss is not None and math.isfinite(gy) and math.isfinite(gz):
            dt_tss = (tss - prev_tss) * 1e-6
            if 0.0 < dt_tss <= 0.1:
                cos_p = math.cos(pitch)
                if abs(cos_p) < 0.25:
                    cos_p = math.copysign(0.25, cos_p)
                psi_dot = (gy * math.sin(roll) + gz * math.cos(roll)) / cos_p
                st_gyro["dpsi"] += psi_dot * dt_tss
                st_gyro["has_dpsi"] = True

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

    def on_lpos(raw):
        if st["lpos_first_w"] is None:
            st["lpos_first_w"] = time.monotonic()
        (_ts, tss, xy_valid, z_valid, v_xy_valid, _v_z_valid,
         x, y, z, xy_rst, vx, vy, vz, vxy_rst, hdg_rst,
         dist_bottom_valid, dist_bottom) = lpos_parser.unpack(raw)
        fcs["rng"] = {"_t": time.time(), "dist_bottom": round(float(dist_bottom), 3),
                      "dist_bottom_valid": dist_bottom_valid, "z_valid": z_valid,
                      "xy_valid": xy_valid, "v_xy_valid": v_xy_valid}
        n = now_s()
        if n <= 0.0:
            return
        with lock:
            if belly is not None:
                belly.on_lpos(n, vx, vy, vz, dist_bottom, dist_bottom_valid)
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
            t = (tss - st["off_us"]) * 1e-6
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
        fcs["rc"] = {"_t": time.time(), "valid": valid, "data_source": src,
                     "roll": round(float(roll), 3), "pitch": round(float(pitch), 3),
                     "yaw": round(float(yaw), 3), "throttle": round(float(throttle), 3),
                     "aux1": round(float(a1), 3), "aux2": round(float(a2), 3),
                     "aux3": round(float(a3), 3), "aux4": round(float(a4), 3),
                     "aux5": round(float(a5), 3), "aux6": round(float(a6), 3)}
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

    def on_scan(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        with lock:
            newest_scan["data"] = (t, np.array(m.ranges, float), float(m.angle_min), float(m.angle_increment))
        scan_wake.set()

    mapst = {"gmap": gmap, "rmax": r_max_scan, "self_map_active": (self_map is not None)}

    def match_auto_map():
        try:
            matched, g, _res = auto_map.run_match(worker=self_map_worker)
            if matched and g is not None:
                if getattr(g, "_thick_tables", None) is None:
                    _thick_wall_tables_of(g)
                with lock:
                    mapst["gmap"] = g
                    mapst["rmax"] = float(a.lidar_rmax) if a.lidar_rmax is not None else auto_map._rmax
                    mapst["self_map_active"] = False
            print("pos_supervisor: auto-map %s: %s" % (auto_map.status, auto_map.info), flush=True)
        finally:
            auto_map.searching_bg = False

    def extend_auto_map(t, g_cur):
        try:
            ok_e, g_new, msg_e = auto_map.run_extend(t, g_cur, worker=self_map_worker)
            if ok_e and g_new is not None:
                if getattr(g_new, "_thick_tables", None) is None:
                    _thick_wall_tables_of(g_new)
                with lock:
                    mapst["gmap"] = g_new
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
        g = self_map.build(worker=self_map_worker, save_path=save_path)
        if g is not None:
            if getattr(g, "_thick_tables", None) is None:
                _thick_wall_tables_of(g)
            with lock:
                mapst["gmap"] = g
            if auto_map.mode == "auto":
                auto_map.on_self_map_built(save_path, g)
                with lock:
                    mapst["self_map_active"] = False
        print("pos_supervisor: self map %s: %s" % (self_map.state, self_map.info), flush=True)

    def rebuild_self_map(t):
        g = self_map.rebuild(t, worker=self_map_worker)
        if g is not None:
            if getattr(g, "_thick_tables", None) is None:
                _thick_wall_tables_of(g)
            with lock:
                mapst["gmap"] = g
        mapst["rebuilding"] = False

    def lidar_worker():
        yaw_off = math.radians(a.lidar_yaw)
        rmin_scan = 0.15 if a.sim else 0.35
        last_snap_t = -1e18
        last_err_snap = {}
        last_search_w = -1e18
        last_wide_w = -1e18
        consec_empty = 0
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
            t_scan, ranges, angle_min, angle_inc = sc
            with lock:
                gmap = mapst["gmap"]
                r_max_cur = mapst["rmax"]
                sm_active = mapst.get("self_map_active", False)
            if gmap is None:
                # Auto-Map search & parallel SelfMap collection (zero wasted time if no saved map matches)
                with lock:
                    ek = sup.ekf_at(t_scan)
                if ek is None or ek[9] < a.lidar_min_height:
                    continue
                L, _ = level_scan(ranges, angle_min + yaw_off, angle_inc, ek[6], -ek[7], a.lidar_mount,
                                  rmin=rmin_scan, rmax=r_max_cur, height=ek[9])
                if auto_map.mode == "auto" and auto_map.status == "searching" and not auto_map.searching_bg:
                    auto_map.add_probe(t_scan, L, ek)
                    if auto_map.probe_ready(t_scan):
                        auto_map.searching_bg = True
                        threading.Thread(target=match_auto_map, daemon=True).start()
                if self_map is not None and sm_active and self_map.state == "collecting":
                    self_map.add(t_scan, L, ek)
                    auto_waiting_first = (auto_map.mode == "auto" and auto_map.status == "searching"
                                          and auto_map._search_attempts == 0)
                    if self_map.ready(t_scan) and not auto_map.searching_bg and not auto_waiting_first:
                        self_map.state = "building"
                        if auto_map.mode == "auto":
                            auto_map.status = "building"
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
                has_map = (sup.map_to_ekf is not None)
                relock_min_pts = sup.lidar_relock_min_pts
                relock_min_inl = sup.lidar_relock_min_inl
            if ek is None or prior is None:
                continue
            hagl = ek[9]
            if hagl < a.lidar_min_height:
                continue
            c0 = time.time()
            w_now = time.monotonic()
            # FRD roll/pitch -> FLU levelling: roll same sign, pitch negated
            L, _ = level_scan(ranges, angle_min + yaw_off, angle_inc, ek[6], -ek[7], a.lidar_mount,
                              rmin=rmin_scan, rmax=r_max_cur, height=hagl)
            n_raw = len(L)
            prior_ekf = prior.copy()
            prior_icp = prior.copy()
            did_search = 0
            if n_raw < 16:
                dt_ms = (time.time() - c0) * 1e3
                with lock:
                    status = sup.on_lidar_fix(t_scan, None, 0, 0.0, n_raw, now=now_s())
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
                # skips expensive grid search whenever EKF drift is inside ICP's capture basin.
                fix = icp(gmap, L, prior_ekf)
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
                if fix is None or fix.get("n", 0) == 0:
                    consec_empty += 1
                else:
                    consec_empty = 0
                want_search = _should_lidar_search(need_search, fix, local_relock_ok, a.lidar_min_inl, a.lidar_min_pts)
                srch_period = 1.0 if (need_search and consec_empty >= 3) else 0.40
                wide_period = 3.0 if (need_search and consec_empty >= 3) else 1.50
                if want_search and (w_now - last_search_w) >= srch_period:
                    last_search_w = w_now
                    prior_s, _ = search(gmap, L, prior_ekf, xy=a.search_xy, yaw_deg=a.search_yaw)
                    fix_s = icp(gmap, L, prior_s)
                    did_search = 1
                    if _accept_search_fix(need_search, fix, fix_s, prior_ekf, a.lidar_min_inl):
                        fix = fix_s
                        prior_icp = prior_s
                        if fix.get("n", 0) > 0:
                            consec_empty = 0
                if (need_search and (fix is None or fix["rank"] < 3 or fix["inl"] < a.lidar_min_inl)
                        and (w_now - last_wide_w) >= wide_period):
                    wide_xy = max(a.search_xy, 1.5)
                    wide_yaw = max(a.search_yaw, 15.0)
                    if wide_xy > a.search_xy or wide_yaw > a.search_yaw:
                        last_wide_w = w_now
                        prior_w, _ = search(gmap, L, prior_ekf, xy=wide_xy, yaw_deg=wide_yaw)
                        fix_w = icp(gmap, L, prior_w)
                        did_search = 2
                        if _accept_search_fix(need_search, fix, fix_w, prior_ekf, a.lidar_min_inl):
                            fix = fix_w
                            prior_icp = prior_w
                            if fix.get("n", 0) > 0:
                                consec_empty = 0
            dt_ms = (time.time() - c0) * 1e3
            with lock:
                if fix is not None:
                    status = sup.on_lidar_fix(t_scan, fix["pose"], fix["rank"], fix["inl"], fix["n"],
                                              now=now_s(), u_perp=fix.get("u_perp"),
                                              lxy=fix.get("lxy"), thr=fix.get("thr"))
                else:
                    status = sup.on_lidar_fix(t_scan, None, 0, 0.0, 0, now=now_s())
                m2e = sup.map_to_ekf
                st["icp_ms"].append(dt_ms)
            if status == "relock_wait" and fix is not None:
                relock_hint = (np.array(fix["pose"], dtype=float), np.array(prior_ekf, dtype=float), w_now)
            elif status in ("relock", "ok", "init"):
                relock_hint = None
            if (auto_map.mode == "auto" and fix is not None and auto_map.active_map_path
                    and not auto_map.updating_bg):
                spd_xy = math.hypot(ek[3], ek[4])
                tilt_d = math.degrees(math.hypot(ek[6], ek[7]))
                if auto_map.record_fix(t_scan, L, fix["pose"], prior_ekf, status, fix["rank"], fix["inl"],
                                       spd_xy, tilt_d, gmap, lxy=fix.get("lxy")):
                    auto_map.updating_bg = True
                    threading.Thread(target=extend_auto_map, args=(t_scan, gmap), daemon=True).start()
            elif (auto_map.mode != "auto" and self_map is not None and sm_active and fix is not None
                    and not mapst.get("rebuilding")
                    and self_map.grow(t_scan, L, fix["pose"], status, fix["rank"], fix["inl"])):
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
            return
        n = now_s()
        if n <= 0.0:
            return
        with lock:
            hold, low_h, zero_v = land_state(sup)
            sup.set_land_hold(hold)
            stt = fcs.get("status") or {}
            sup.auto_nav = (time.time() - stt.get("_t", 0.0) < 3.0) and (stt.get("nav_state") in (3, 5, 14))
            if belly is not None:
                belly.ground = hold and low_h
            bv = belly.velocity(n) if belly is not None else None
            out = sup.step(n, vel_aiding_ok=(bv is not None))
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
            d = {"_t": time.time()}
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
            if key == "battery":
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
             ("arming_state", "nav_state", "pre_flight_checks_pass", "failsafe", "usb_connected"), False),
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
            bat_v = bat_d.get("voltage_v") if (time.time() - bat_d.get("_t", 0.0) < 5.0) else None
            d = parse_esc_status(m, bat_v=bat_v)
            d["_t"] = time.time()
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
        node.create_subscription(LaserScan, a.scan_topic, on_scan, qos_profile_sensor_data)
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
            ep = list(sup.ekf_pos) if sup.ekf_pos is not None else None
            ev = list(sup.ekf_vel) if sup.ekf_vel is not None else None
            ep_t = sup.ekf_lpos_t
            src = sup.active_source
            hh = sup.hover_hold
            reanc = sup.reanchors
            sess = sup.vio_sessions
        o = {
            "t": now_w,
            "rate_hz": rate_hz,
            "lag_ms": lag_ms,
            "session": sess,
            "waiting_fc": not st["ts_ok"],
            "source": src,
            "vel_src": st.get("vel_src", "none"),
            "ekf_vel_suspect": bool(now_s() < sup.ekf_vel_suspect_until),
            "hover_hold": hh,
            "reanchors": reanc,
        }
        if self_map is not None:
            o["self_map"] = self_map.status()
        o["auto_map"] = auto_map.status_dict()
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
        o["fc"] = {k: dict((f, v) for f, v in d.items() if f != "_t") for k, d in fcs_snap.items()}
        for k, d in fcs_snap.items():
            o["fc"][k]["age"] = round(now_w - d["_t"], 2)
        esc_d = o["fc"].get("esc")
        if esc_d and esc_d.get("age", 99.0) < 5.0:
            o["esc_max_c"] = esc_d.get("max_c")
            o["esc_temps_c"] = esc_d.get("temps_c")
            o["esc_edt_suspect"] = bool(esc_d.get("edt_suspect"))
        else:
            o["esc_max_c"] = None
            o["esc_temps_c"] = None
            o["esc_edt_suspect"] = False
        try:
            d_sf = os.path.dirname(a.state_file)
            if d_sf:
                os.makedirs(d_sf, exist_ok=True)
            tmp = a.state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(o, f)
            os.replace(tmp, a.state_file)
        except OSError:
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
                with lock:
                    belly.on_frame(p)
        threading.Thread(target=belly_rx, daemon=True).start()

    node.create_timer(1.0 / a.rate, tick)
    if poll is not None:
        node.create_timer(1.0 / a.poll_hz, poll.drain)
    node.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    if a.state_file:
        node.create_timer(0.2, write_state, clock=Clock(clock_type=ClockType.STEADY_TIME))

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if self_map_worker is not None:
            self_map_worker.close()
        if poll is not None:
            poll.close()
        node.destroy_node()
        if belly is not None:
            belly.close()
        if log_f is not None:
            log_f.close()
        if lidar_log is not None:
            lidar_log.close()
        if scan_log is not None:
            scan_log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
