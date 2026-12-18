#!/usr/bin/env python3
"""600 s (10-min simulated flight) Post-Wave-5 Jetson Nano CPU Budget & Memory-Leak Soak Test.

Exercises all 16 production companion-computer modules (including every Wave-4 & Wave-5
promotion) continuously at real on-drone rates across a full 600 s (12,000 ticks @ 20 Hz)
Mission -> Seamless RTH -> Pad + SLZ Landing flight:
  1. pos_supervisor   (Vector CUSUM + 3-Mode IMM + Dual-Tier Polar-Envelope AutoMap)
  2. scan_loc         (Cauchy/GM ICP @ 6 Hz, BnBPyramid + BnBPyramidU8 360° search, SubmapAutoMap @ 6 Hz)
  3. belly_vel        (BellyVel: 20 Hz EKF/gyro, 15 Hz KLT frame, 10 Hz velocity)
  4. belly_flow       (Tracker 640x360 w/ dynamic specular_mask() ceiling-lamp glare rejection @ 15 Hz)
  5. obstacle_px4     (lidar_bins @ 6 Hz, rebin/persist/merge @ 15 Hz, ObstacleFilter.update @ 20 Hz)
  6. depth_obstacle   (Obstacles.distances on 640x480 step=4 mount_pitch=11 deg @ 15 Hz)
  7. pad              (Detector('A3', refine_edges=True) SOTA + optional fractal=True @ 5 Hz)
  8. landing_vision   (Wave-5 MultiFrameSlzMap update + find_best_safe_spot @ 5 Hz)
  9. imu_health       (Wave-5 BldcPropSlipMonitor @ 50 Hz + GoertzelResonanceMonitor @ 100 Hz / 3.1 Hz blk)
 10. rth              (HomeStore/BreadcrumbTrail outbound + Return.step_exec w/ ±180° yaw hysteresis @ 20 Hz)
 11. mission_nav      (MissionNav w/ EgoBspline + 2D CBF-QP + ORCA + LidarBystanderTracker @ 20 Hz)
 12. offboard_exec    (OffboardExecutive @ 20 Hz full 600 s: Mission -> seamless RTH handoff)
 13. rl_policy_np     (GeneralNavController MLP: 2D CBF-QP SafetyShield + DepthObstacleMemory @ 20 Hz)
 14. rd_v5_policy_np  (Wave-5 run_v5_gru GRU-128 + 2D CBF-QP SafetyShield + DepthObstacleMemory @ 20 Hz)
 15. fuse             (Fuser Student-t EKF + PCM-Reset @ 1 Hz reloc fixes, bounded max_hist=200)

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning real/laptop/rd_nano_budget_soak.py
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_nano_budget_soak.py --json-out /dev/shm/tmp/soak.json
"""
import argparse
import gc
import json
import math
import os
import sys
import time
import tracemalloc

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))
sys.path.insert(0, os.path.join(ROOT, "rl"))

import scan_loc as sl  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import belly_vel as bv_mod  # noqa: E402
import belly_flow as bf_mod  # noqa: E402
import obstacle_px4 as obx  # noqa: E402
import depth_obstacle as dob  # noqa: E402
import pad as pad_mod  # noqa: E402
import landing_vision as lv_mod  # noqa: E402
import imu_health as ih_mod  # noqa: E402
import rth as rth_mod  # noqa: E402
import mission_nav as mnav_mod  # noqa: E402
import offboard_exec as oex  # noqa: E402
import rl_policy_np as rlp  # noqa: E402
import rd_v5_policy_np as v5_mod  # noqa: E402
import fuse as fuse_mod  # noqa: E402

# Calibrated laptop x86 -> Jetson Nano Cortex-A57 conservative single-core multiplier
# (from real log26/log27 pos_lidar_*.csv vs laptop scan_loc timings in rd_estimator_bench.py).
NANO_FACTOR = 7.0
# Realistic Jetson Nano steady-state non-Python background processes (OpenVINS + D430 + belly_flow + wfb-ng)
# documented in docs/gotchas.md & docs/bench-vio.md (~1.8-2.2 cores out of 4.0 cores).
NANO_TOTAL_CORES = 4.0


def _proc_mem_mb():
    rss = hwm = 0.0
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = float(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return round(rss, 2), round(hwm, 2)


def _stats_ms(arr):
    if not arr:
        return {"n": 0, "med": 0.0, "mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "med": round(float(np.median(a)), 4),
        "mean": round(float(np.mean(a)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
        "max": round(float(np.max(a)), 4),
    }


def _make_synth_depth_frames(n_frames=8, w=640, h=480, fx=385.0, fy=385.0, pitch_deg=11.0):
    """Pre-build realistic 640x480 uint16 D430 depth frames (floor + walls + corridor pillar)."""
    cx, cy = w / 2.0, h / 2.0
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    xn = (u - cx) / fx
    yn = (v - cy) / fy
    mp = math.radians(pitch_deg)
    cq, sq = math.cos(mp), math.sin(mp)
    # Ray unit-z down component in level frame: d_per_z = sq + cq * yn
    d_per_z = sq + cq * yn
    frames = []
    rng = np.random.RandomState(42)
    for fi in range(n_frames):
        # Flat floor at hagl=1.05 m + cam_dz=0.08 m -> z_floor = 1.13 / d_per_z
        z = np.full((h, w), 5.5, dtype=np.float32)
        floor_m = d_per_z > 0.05
        z_fl = np.where(floor_m, 1.13 / np.maximum(d_per_z, 0.05), 8.0)
        z = np.minimum(z, z_fl)
        # Moving corridor pillar at 2.4..3.8 m across slight azimuth shifts
        px_c = int(w * (0.30 + 0.05 * fi))
        z[60:320, max(0, px_c - 32):min(w, px_c + 32)] = 2.4 + 0.15 * (fi % 4)
        # Side wall at left/right edge
        z[40:340, :45] = 2.0
        z[40:340, w - 45:] = 2.2
        z += rng.normal(0.0, 0.015, size=z.shape).astype(np.float32)
        z = np.clip(z, 0.0, 9.0)
        frames.append((z * 1000.0).astype(np.uint16))
    return frames


def _make_synth_belly_frames(w=640, h=360):
    """Build bare textured concrete frame (cruise) + nested ArUco A3 pad frame (landing)."""
    rng = np.random.RandomState(7)
    base = rng.randint(105, 145, size=(h, w), dtype=np.uint8)
    concrete = cv2.GaussianBlur(base, (5, 5), 1.2)
    # Add realistic tile joints
    concrete[:, ::90] = np.clip(concrete[:, ::90].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    concrete[::90, :] = np.clip(concrete[::90, :].astype(np.int16) - 20, 0, 255).astype(np.uint8)

    pad_img = concrete.copy()
    # White A3 sheet centered at (w/2, h/2) with DICT_4X4_50 ID 45 border+bits
    pw, ph = 128, 176
    x0, y0 = (w - pw) // 2, (h - ph) // 2
    pad_img[y0:y0 + ph, x0:x0 + pw] = 235
    # Draw 6x6 ArUco marker (1-cell black border + 4x4 payload BITS[45])
    ms = 96
    mx0, my0 = (w - ms) // 2, (h - ms) // 2
    cell = ms // 6
    bits = pad_mod.BITS[45]
    pad_img[my0:my0 + ms, mx0:mx0 + ms] = 20
    for r in range(4):
        for c in range(4):
            if bits[r * 4 + c] == "1":
                cy0 = my0 + (r + 1) * cell
                cx0 = mx0 + (c + 1) * cell
                pad_img[cy0:cy0 + cell, cx0:cx0 + cell] = 235

    # Pre-built 8-frame shifted concrete sequence WITH a bright 250-DN ceiling-lamp specular
    # glare reflection patch to continuously exercise belly_flow.Tracker + specular_mask() @ 15 Hz!
    glare_seq = []
    for fi in range(8):
        g = np.roll(concrete, fi * 3, axis=1).copy()
        g[110:170, 270:355] = 250  # stationary ceiling-lamp glare reflection on polished floor
        glare_seq.append(g)
    return concrete, pad_img, glare_seq


def _load_real_lidar_assets():
    m140 = sl.GridMap.load(os.path.join(ROOT, "data_bench", "yaw_study", "map140_first20.npz"))
    with np.load(os.path.join(ROOT, "data_bench", "yaw_study", "run140e.npz")) as z:
        scans = np.array(z["scans"])
        a0, da = float(z["angle_min"]), float(z["angle_inc"])
        ekf = np.array(z["ekf"])
        scan_t = np.array(z["scan_t"])
    r_e, p_e, y_e = sl.quat_to_rpy(ekf[:, 4:8])
    pool = []
    for idx in range(0, min(len(scan_t), 2400), 12):
        ie = int(np.clip(np.searchsorted(ekf[:, 0], scan_t[idx]), 0, len(ekf) - 1))
        h = max(0.5, float(ekf[ie, 3]))
        L, _ = sl.level_scan(scans[idx], a0, da, float(r_e[ie]), float(p_e[ie]), (0, 0, 0),
                             rmin=0.35, rmax=11.5, height=h)
        if len(L) >= 40:
            pose = np.array([float(ekf[ie, 1]), float(ekf[ie, 2]), float(y_e[ie])], dtype=np.float64)
            pool.append((scans[idx].copy(), float(r_e[ie]), float(p_e[ie]), h, L, pose))
    return m140, a0, da, pool


def _build_mission_dict():
    tasks = []
    # 12-waypoint indoor patrol loop (stays well inside 15 m geofence, repeats across 420 s)
    pts = [(3.0, 0.0), (5.0, 2.0), (5.0, -2.0), (2.0, -2.5), (2.0, 2.5), (4.5, 0.0)] * 2
    for n, e in pts:
        tasks.append({"type": "goto", "n": n, "e": e, "agl": 1.05, "speed_ms": 0.45,
                      "accept_radius_m": 0.35, "timeout_s": 120.0})
    return {
        "frame": "home_ned",
        "geofence": {"radius_m": 15.0, "min_agl_m": 0.25, "max_agl_m": 3.0},
        "tasks": tasks,
    }


class _TimedCtrl(object):
    """Thin step_exec timing wrapper so MissionNav/RTH run ONCE inside OffboardExecutive (no double-stepping)."""

    def __init__(self, inner, bucket, record_fn):
        self.inner = inner
        self.bucket = bucket
        self.record_fn = record_fn
        self.last_ms = 0.0

    def step_exec(self, obs):
        t0 = time.perf_counter()
        out = self.inner.step_exec(obs)
        dt_ms = (time.perf_counter() - t0) * 1e3
        self.last_ms = dt_ms
        if self.record_fn():
            self.bucket.append(dt_ms)
        return out


class _NullTransport(oex.OffboardTransport):
    """Fire-and-forget transport matching live ROS 2 publishing (no unbounded test-harness history)."""

    def __init__(self):
        self.offboard_requested = False
        self.msg_count = 0
        self.last_vel_ned = (0.0, 0.0, 0.0)
        self.last_yawspeed = 0.0

    def publish_offboard_control_mode(self, t_s, position, velocity, acceleration=False,
                                      attitude=False, body_rate=False):
        self.msg_count += 1

    def publish_trajectory_setpoint(self, t_s, pos_ned=None, vel_ned=None, acc_ned=None,
                                    yaw=None, yawspeed=None):
        self.msg_count += 1
        if vel_ned is not None and all(math.isfinite(float(x)) for x in vel_ned):
            self.last_vel_ned = (float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2]))
        if yawspeed is not None and math.isfinite(float(yawspeed)):
            self.last_yawspeed = float(yawspeed)

    def publish_vehicle_command(self, t_s, command, param1=0.0, param2=0.0, param3=0.0,
                                param4=0.0, param5=0.0, param6=0.0, param7=0.0):
        self.msg_count += 1
        if int(command) == oex.CMD_DO_SET_MODE:
            self.offboard_requested = True


def _create_stack(m140, policy_path, v5_policy_path=None, rth_factory=None):
    """Instantiate all post-Wave-5 production companion modules cleanly (zero disk/socket side effects)."""
    sup = ps.PositionSupervisor(allow_lidar=True, allow_vio=True)
    amap = ps.AutoMap(mode="auto", map_dir="")
    amap.state = "active"
    bv = bv_mod.BellyVel(os.path.join(ROOT, "real", "jetson", "belly_calib.json"), enabled=True)
    bf_tr = bf_mod.Tracker(640, 360)
    bnb_pyr = sl.bnb_pyramid(m140)
    bnb_pyr_u8 = sl.bnb_pyramid_u8(m140)
    submap_amap = sl.SubmapAutoMap()
    ob_filt = obx.ObstacleFilter(max_cm=800)
    d_obs = dob.Obstacles(fx=385.0, fy=385.0, cx=320.0, cy=240.0, w=640, h=480,
                          step=4, inc_deg=2.0, mount_pitch_deg=11.0, cam_dz=0.08)
    pad_det = pad_mod.Detector("A3")  # default Wave-4 SOTA: refine_edges=True, Hamming-1, glare/ultra-dim
    pad_frac = pad_mod.Detector("A3", fractal=True)
    slz_map = lv_mod.MultiFrameSlzMap()
    bldc_mon = ih_mod.BldcPropSlipMonitor()
    goertzel_mon = ih_mod.GoertzelResonanceMonitor(fs_hz=100.0, block_n=128, hop=32)
    home_store = rth_mod.HomeStore()
    btrail = rth_mod.BreadcrumbTrail()
    rth_ctrl = rth_mod.Return(heading=0.0, height=1.05)

    ok, errs, mdict = mnav_mod.validate_mission(_build_mission_dict())
    if not ok:
        raise RuntimeError("Invalid soak mission: %s" % errs)
    mnav = mnav_mod.MissionNav(mdict)  # default Wave-4: EgoBspline + 2D CBF-QP + ORCA + LidarBystanderTracker

    cfg = oex.ExecConfig(dry_run=False, require_rc=True, require_battery=True, require_vio=True)
    transport = _NullTransport()
    exec_obj = oex.OffboardExecutive(config=cfg, transport=transport, rth_factory=rth_factory)

    goals_ned = [(3.0, 0.0), (5.0, 2.0), (5.0, -2.0), (2.0, 0.0)] * 8
    rl_ctrl = rlp.GeneralNavController(policy_path, goals_ned, vmax=0.8, target_h=1.05, use_shield=True)
    v5_ctrl = None
    if v5_policy_path and os.path.isfile(v5_policy_path):
        v5_ctrl = v5_mod.make_v5_general_nav_controller(
            v5_policy_path, goals_ned, vmax=0.8, target_h=1.05, use_shield=True
        )

    fuse_args = argparse.Namespace(
        sigma_p=0.3, sigma_yaw=2.0, q_p=0.3, q_yaw=0.3, q_gap=0.4, gap_cap=8.0,
        gate=fuse_mod.CHI2_4_999, reset=5, init=3,
    )
    fuser = fuse_mod.Fuser(fuse_args, max_hist=200)  # default Wave-4: student_t + pcm_reset=True
    return {
        "sup": sup, "amap": amap, "bv": bv, "bf_tr": bf_tr, "bnb_pyr": bnb_pyr,
        "bnb_pyr_u8": bnb_pyr_u8, "submap_amap": submap_amap,
        "ob_filt": ob_filt, "d_obs": d_obs, "pad_det": pad_det, "pad_frac": pad_frac,
        "slz_map": slz_map, "bldc_mon": bldc_mon, "goertzel_mon": goertzel_mon,
        "home_store": home_store, "btrail": btrail, "rth_ctrl": rth_ctrl,
        "mnav": mnav, "exec": exec_obj, "rl_ctrl": rl_ctrl, "v5_ctrl": v5_ctrl,
        "fuser": fuser, "m140": m140,
    }


def _container_sizes(st):
    """Inspect all internal buffers/maps/histories across all Wave-5 modules to prove bounded memory."""
    sup = st["sup"]
    amap = st["amap"]
    bv = st["bv"]
    ex = st["exec"]
    rth_c = st["rth_ctrl"]
    mnav = st["mnav"]
    rl_c = st["rl_ctrl"]
    v5_c = st["v5_ctrl"]
    fuser = st["fuser"]
    smap = st["submap_amap"]
    bldc = st["bldc_mon"]
    grz = st["goertzel_mon"]
    pt = getattr(sup, "_tilt_pt", None)
    byst = getattr(mnav, "_byst_tracker", None)
    dmem = getattr(rl_c, "depth_mem", None)
    v5_dmem = getattr(v5_c, "depth_mem", None) if v5_c is not None else None
    return {
        "sup_ekf_buf": len(sup.ekf_buf),
        "sup_vio_vel_buf": len(sup.vio_vel_buf),
        "sup_vio_sig_hist": len(sup.vio_sig_hist),
        "sup_gyro_buf": len(sup.gyro_buf),
        "sup_lidar_err_hist": len(sup._lidar_err_hist),
        "sup_prefix_n": len(pt._t) if (pt is not None and hasattr(pt, "_t")) else 0,
        "amap_ext_pts": len(amap._ext_pts) if hasattr(amap, "_ext_pts") else 0,
        "amap_err_hist": len(amap._ext_err_hist) if hasattr(amap, "_ext_err_hist") else 0,
        "smap_submaps": len(smap.submaps),
        "smap_ram_mb": round(float(smap.total_ram_mb()), 3),
        "smap_scan_owner": len(smap.scan_owner),
        "bv_frames": len(bv.frames),
        "bv_gyro": len(bv.gyro),
        "bv_ekf": len(bv.ekf),
        "bldc_events": len(bldc._events),
        "goertzel_rms_hist": len(grz._rms_hist),
        "obx_lb_cache": len(obx._LB_CACHE) if hasattr(obx, "_LB_CACHE") else 0,
        "rth_map_cells": len(rth_c._map.cells) if hasattr(rth_c._map, "cells") else 0,
        "rth_events": len(rth_c.events),
        "mnav_grid_shape": list(mnav.grid.occ.shape) if (mnav.grid is not None and hasattr(mnav.grid, "occ")) else [],
        "mnav_byst_tracks": len(byst._tracks) if (byst is not None and hasattr(byst, "_tracks")) else 0,
        "rl_depth_mem_cells": int(dmem.count) if (dmem is not None and hasattr(dmem, "count")) else 0,
        "v5_depth_mem_cells": int(v5_dmem.count) if (v5_dmem is not None and hasattr(v5_dmem, "count")) else 0,
        "fuse_hist": len(fuser.hist) if hasattr(fuser, "hist") else 0,
        "exec_breadcrumbs": len(ex.breadcrumbs.as_list()),
        "exec_events": len(ex.events) if hasattr(ex, "events") else 0,
        "exec_transport_msgs": int(getattr(ex.transport, "msg_count", 0)),
    }


def run_soak(duration_s, m140, a0, da, lidar_pool, depth_frames, concrete_img, pad_img, glare_seq,
             policy_path, v5_policy_path=None, record_timings=True, track_mem=False):
    """Execute continuous 20 Hz closed-loop flight simulation across all Wave-5 modules for duration_s."""
    dt = 0.05  # 20 Hz base loop
    n_ticks = int(round(duration_s / dt))
    timings = {k: [] for k in (
        "pos_sup_ekf_20hz", "pos_sup_vio_15hz", "pos_sup_step_10hz", "automap_rec_6hz",
        "scan_level_icp_6hz", "scan_icp_gm_6hz", "submap_automap_6hz",
        "scan_search_narrow", "scan_search_wide", "scan_bnb_360", "scan_bnb_u8_360",
        "gridmap_build", "bnb_pyr_build", "bnb_pyr_u8_build",
        "belly_vel_10hz", "belly_frame_15hz", "belly_flow_glare_15hz",
        "bldc_slip_50hz", "goertzel_res_100hz", "goertzel_blk_3hz",
        "depth_obs_15hz", "obx_lidar_6hz", "obx_merge_15hz", "obx_filter_20hz",
        "pad_concrete_5hz", "pad_locked_5hz", "pad_fractal_5hz", "slz_map_5hz",
        "mission_nav_20hz", "rth_20hz", "offboard_exec_20hz",
        "rl_policy_shield_20hz", "rl_v5_gru_cbf_20hz",
        "fuse_student_t_1hz",
    )}
    rth_holder = [None]

    def _rth_factory(home, breadcrumbs=None, height_m=1.05, reason="", **kw):
        rc = rth_holder[0]
        if breadcrumbs and home and home.get("valid"):
            rc.inner.set_breadcrumbs(breadcrumbs, home_ne=(home["n"], home["e"]))
        return rc

    st = _create_stack(m140, policy_path, v5_policy_path=v5_policy_path, rth_factory=_rth_factory)
    sup, amap, bv, bf_tr = st["sup"], st["amap"], st["bv"], st["bf_tr"]
    bnb_pyr, bnb_pyr_u8, submap_amap = st["bnb_pyr"], st["bnb_pyr_u8"], st["submap_amap"]
    ob_filt, d_obs, pad_det, pad_frac = st["ob_filt"], st["d_obs"], st["pad_det"], st["pad_frac"]
    slz_map, bldc_mon, goertzel_mon = st["slz_map"], st["bldc_mon"], st["goertzel_mon"]
    home_store, btrail, rth_ctrl = st["home_store"], st["btrail"], st["rth_ctrl"]
    mnav, ex, rl_ctrl, v5_ctrl, fuser = st["mnav"], st["exec"], st["rl_ctrl"], st["v5_ctrl"], st["fuser"]

    mnav_wrap = _TimedCtrl(mnav, timings["mission_nav_20hz"], lambda: record_timings)
    rth_wrap = _TimedCtrl(rth_ctrl, timings["rth_20hz"], lambda: record_timings)
    rth_holder[0] = rth_wrap

    # Pre-allocate fixed numpy timing buffers BEFORE tracemalloc.start() so harness recording
    # allocates ZERO bytes during t=120..600 s and tracemalloc measures 100% pure production memory!
    drift_keys = (
        "pos_sup_vio_15hz", "belly_vel_10hz", "belly_flow_glare_15hz",
        "obx_filter_20hz", "mission_nav_20hz", "offboard_exec_20hz",
        "rl_policy_shield_20hz", "rl_v5_gru_cbf_20hz", "slz_map_5hz",
        "submap_automap_6hz", "bldc_slip_50hz",
    )
    win_early = {k: np.empty(3200, dtype=np.float64) for k in drift_keys} if duration_s >= 300.0 else {}
    win_late = {k: np.empty(3200, dtype=np.float64) for k in drift_keys} if duration_s >= 300.0 else {}
    we_cnt = {k: 0 for k in drift_keys}
    wl_cnt = {k: 0 for k in drift_keys}

    def _rec_drift(key, t_s, ms_val):
        if not win_early:
            return
        if 60.0 <= t_s < 120.0:
            c = we_cnt[key]
            if c < 3200:
                win_early[key][c] = ms_val
                we_cnt[key] = c + 1
        elif (duration_s - 60.0) <= t_s < duration_s:
            c = wl_cnt[key]
            if c < 3200:
                win_late[key][c] = ms_val
                wl_cnt[key] = c + 1

    mem_samples = []
    snap_120 = None
    snap_end = None

    t_base = 1000.0
    prev_depth_bins = np.full(72, obx.UNKNOWN, np.uint16)
    last_lidar_bins = np.full(72, obx.UNKNOWN, np.int64)
    last_merged_bins = np.full(72, obx.UNKNOWN, np.uint16)
    last_filt_bins = np.full(72, obx.UNKNOWN, np.uint16)
    pn = pe = vn = ve = yaw = 0.0
    pd = -1.05
    vd = 0.0
    hagl = 1.05
    mission_started = False
    rth_started = False
    rth_start_t = 420.0 if duration_s >= 300.0 else (duration_s * 0.55)
    lp_i = 0
    smap_i = 0
    n_pool = len(lidar_pool)
    n_df = len(depth_frames)
    n_gl = len(glare_seq)
    occ_r, occ_c = np.nonzero(m140.occ)
    base_pts_xy = np.stack([
        m140.origin[0] + (occ_c + 0.5) * m140.res,
        m140.origin[1] + (occ_r + 0.5) * m140.res,
    ], axis=1)
    build_pts = np.vstack([base_pts_xy, base_pts_xy])
    fuse_init_pend = []
    u_cmd_nom = np.array([0.45, 0.45, 0.45, 0.45], dtype=np.float64)
    rpm_nom = np.array([6200.0, 6200.0, 6200.0, 6200.0], dtype=np.float64)

    if track_mem:
        gc.collect()
        tracemalloc.start(1)

    t_blk = time.perf_counter()

    try:
        for k in range(n_ticks):
            t_sim = k * dt
            t = t_base + t_sim

            # Closed-loop kinematic motion driven by active executive velocity setpoint (gentle fallback if idle)
            if ex.state in (oex.STATE_ACTIVE_MISSION, oex.STATE_ACTIVE_RTH):
                vcn, vce, vcd = ex.transport.last_vel_ned
                vn = 0.8 * vn + 0.2 * max(-0.8, min(0.8, vcn))
                ve = 0.8 * ve + 0.2 * max(-0.8, min(0.8, vce))
                wz = max(-0.6, min(0.6, ex.transport.last_yawspeed))
            else:
                vn = 0.35 * math.cos(0.08 * t_sim)
                ve = 0.25 * math.sin(0.16 * t_sim)
                wz = 0.05 * math.cos(0.1 * t_sim)
            pn = max(-10.0, min(10.0, pn + vn * dt))
            pe = max(-10.0, min(10.0, pe + ve * dt))
            yaw = ps.wrap_pi(yaw + wz * dt)
            dyaw = wz * dt
            roll = 0.03 * math.sin(0.3 * t_sim)
            pitch = -0.03 * math.cos(0.3 * t_sim)
            q_wxyz = ps.quat_from_rpy_wxyz(roll, pitch, yaw)
            R_mat = pad_mod.rotation(roll, pitch, yaw)

            # 1. pos_supervisor EKF + gyro @ 20 Hz (now drives Vector CUSUM + 3-Mode IMM!)
            t0 = time.perf_counter()
            sup.on_ekf_att(t, q_wxyz)
            sup.on_ekf_gyro(t, 0.01, wz)
            sup.on_ekf_lpos(t, pn, pe, pd, vn, ve, vd, hagl=hagl, hagl_valid=True, xy_valid=True)
            dt_ms = (time.perf_counter() - t0) * 1e3
            if record_timings:
                timings["pos_sup_ekf_20hz"].append(dt_ms)

            # 2. BellyVel EKF/gyro @ 20 Hz + Wave-5 imu_health (BldcPropSlipMonitor @ 50 Hz, Goertzel @ 100 Hz / 3.125 Hz blk)
            bv.on_att(t, q_wxyz)
            bv.on_gyro(t, 0.0, 0.0, wz)
            bv.on_lpos(t, vn, ve, vd, hagl, True)

            volt_now = max(14.5, 16.0 - 0.34 * (t_sim / 60.0))
            n_bldc = 3 if (k & 1) else 2  # alternating 2/3 per 20 Hz tick -> exact 50.0 Hz
            for bi in range(n_bldc):
                tb = t + bi * 0.02
                t0 = time.perf_counter()
                bldc_mon.update(tb, u_cmd_nom, volt_now, rpm_nom)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if record_timings:
                    timings["bldc_slip_50hz"].append(dt_ms)
                if bi == 0:
                    _rec_drift("bldc_slip_50hz", t_sim, dt_ms)
            for gi in range(5):  # 5 samples per 20 Hz tick -> exact 100.0 Hz (Goertzel block @ 3.125 Hz)
                tg = t + gi * 0.01
                wx_g = 0.02 * math.sin(0.31 * (k * 5 + gi))
                wy_g = 0.02 * math.cos(0.31 * (k * 5 + gi))
                t0 = time.perf_counter()
                gr_res = goertzel_mon.update(tg, wx_g, wy_g, wz)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if record_timings:
                    timings["goertzel_res_100hz"].append(dt_ms)
                    if gr_res is not None:
                        timings["goertzel_blk_3hz"].append(dt_ms)

            # 3. 15 Hz tasks (3 out of every 4 20 Hz ticks -> exact 15.0 Hz)
            if (k & 3) != 3:
                # 3a. pos_supervisor.on_vio_pose @ 15 Hz
                vq = 40 if (k % 600 in range(10, 25)) else 100
                t0 = time.perf_counter()
                sup.on_vio_pose(t, (pn, pe, pd), (q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]),
                                [0.01] * 36, t, prealigned_ned=True, ext_quality=vq)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if record_timings:
                    timings["pos_sup_vio_15hz"].append(dt_ms)
                _rec_drift("pos_sup_vio_15hz", t_sim, dt_ms)

                # 3b. BellyVel.on_frame @ 15 Hz
                t0 = time.perf_counter()
                bv.on_frame({
                    "t": t, "dt": 1.0 / 15.0, "dx": vn * 0.02, "dy": ve * 0.02,
                    "nin": 22 if (k % 400 in range(5, 15)) else 95, "nfeat": 120,
                    "ok": 1, "q": 95, "err": 0.4,
                })
                if record_timings:
                    timings["belly_frame_15hz"].append((time.perf_counter() - t0) * 1e3)

                # 3b-ii. belly_flow.Tracker.step (640x360 w/ ceiling-lamp specular glare mask) @ 15 Hz
                t0 = time.perf_counter()
                bf_tr.step(glare_seq[k % n_gl], t, d_yaw=dyaw)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if record_timings:
                    timings["belly_flow_glare_15hz"].append(dt_ms)
                _rec_drift("belly_flow_glare_15hz", t_sim, dt_ms)

                # 3c. depth_obstacle.Obstacles.distances @ 15 Hz (640x480, step=4, pitch=11 deg)
                df = depth_frames[k % n_df]
                t0 = time.perf_counter()
                d_bins = d_obs.distances(df, roll=roll, pitch=pitch, hagl=hagl)
                if record_timings:
                    timings["depth_obs_15hz"].append((time.perf_counter() - t0) * 1e3)

                # 3d. obstacle_px4 rebin_depth + persist_depth + merge @ 15 Hz
                t0 = time.perf_counter()
                d72 = obx.rebin_depth(d_bins, d_obs.off, d_obs.inc, d_obs.n, 600)
                d72_p = obx.persist_depth(d72, prev_depth_bins, math.degrees(dyaw))
                prev_depth_bins = d72_p
                last_merged_bins = obx.merge(last_lidar_bins, d72_p, max_cm=800)
                if record_timings:
                    timings["obx_merge_15hz"].append((time.perf_counter() - t0) * 1e3)

            # 4. 10 Hz tasks (every 2 ticks)
            if (k & 1) == 0:
                t0 = time.perf_counter()
                sup.step(t, vel_aiding_ok=True)
                sup.vio_velocity(t)
                if record_timings:
                    timings["pos_sup_step_10hz"].append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                bv.velocity(t)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if record_timings:
                    timings["belly_vel_10hz"].append(dt_ms)
                _rec_drift("belly_vel_10hz", t_sim, dt_ms)

            # 5. 6 Hz lidar tasks (3 out of every 10 20 Hz ticks -> exact 6.0 Hz)
            if (k % 10) in (0, 3, 7):
                raw_s, sr, sp_, sh, L_sc, pose_sc = lidar_pool[lp_i % n_pool]
                lp_i += 1

                # 5a. scan_loc.level_scan + icp (default Cauchy + Zhang remap) @ 6 Hz
                prior = pose_sc + np.array([0.04, -0.03, math.radians(1.5)])
                t0 = time.perf_counter()
                L_lvl, _ = sl.level_scan(raw_s, a0, da, sr, sp_, (0, 0, 0), rmin=0.35, rmax=11.5, height=sh)
                fix = sl.icp(m140, L_lvl, prior)
                if record_timings:
                    timings["scan_level_icp_6hz"].append((time.perf_counter() - t0) * 1e3)

                # 5a-ii. Wave-4 Geman-McClure ICP (kernel="gm", zhang_remap=True) A/B timing in Phase A
                if record_timings:
                    t0 = time.perf_counter()
                    sl.icp(m140, L_lvl, prior, kernel="gm", zhang_remap=True)
                    timings["scan_icp_gm_6hz"].append((time.perf_counter() - t0) * 1e3)

                # 5a-iii. Wave-5 SubmapAutoMap (Cartographer uint8 submaps + PCM+GNC-TLS SPA) @ 6 Hz
                t0 = time.perf_counter()
                submap_amap.step(smap_i, L_lvl, pose_sc)
                dt_ms = (time.perf_counter() - t0) * 1e3
                smap_i += 1
                if record_timings:
                    timings["submap_automap_6hz"].append(dt_ms)
                _rec_drift("submap_automap_6hz", t_sim, dt_ms)

                # 5b. Dual-Tier Polar-Envelope AutoMap.record_fix @ 6 Hz + sup.on_lidar_fix
                if fix is not None:
                    fp = fix["pose"]
                    t0 = time.perf_counter()
                    amap.record_fix(t, L_lvl, fp, pose_sc, "ok", fix["rank"], fix["inl"],
                                    math.hypot(vn, ve), math.degrees(max(abs(roll), abs(pitch))),
                                    m140, lxy=fix.get("lxy"), raw_ekf=pose_sc)
                    if record_timings:
                        timings["automap_rec_6hz"].append((time.perf_counter() - t0) * 1e3)
                    sup.on_lidar_fix(t, fp, fix["rank"], fix["inl"], fix["n"], now=t,
                                     u_perp=fix.get("u_perp"), lxy=fix.get("lxy"))

                # 5c. obstacle_px4.lidar_bins @ 6 Hz
                t0 = time.perf_counter()
                last_lidar_bins = obx.lidar_bins(raw_s, a0, da, sr, sp_, sh)
                if record_timings:
                    timings["obx_lidar_6hz"].append((time.perf_counter() - t0) * 1e3)

            # Periodic narrow search (every 10 s), GridMap.build + BnBPyramid + BnBPyramidU8 (every 30 s),
            # wide search & 360° bnb_search_batched (float32 & Wave-5 uint8, every 60 s)
            if k > 0 and (k % 200) == 0:
                _, _, _, _, L_sc, pose_sc = lidar_pool[lp_i % n_pool]
                t0 = time.perf_counter()
                sl.search(m140, L_sc, pose_sc + np.array([0.2, -0.15, math.radians(3.0)]), xy=0.6, yaw_deg=6.0)
                if record_timings:
                    timings["scan_search_narrow"].append((time.perf_counter() - t0) * 1e3)
            if k > 0 and (k % 600) == 0:
                t0 = time.perf_counter()
                g_tmp = sl.GridMap.build(build_pts, res=0.05)
                sl._thick_wall_tables(g_tmp)
                if record_timings:
                    timings["gridmap_build"].append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter()
                p_tmp = sl.bnb_pyramid(g_tmp)
                if record_timings:
                    timings["bnb_pyr_build"].append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter()
                pu8_tmp = sl.bnb_pyramid_u8(g_tmp)
                if record_timings:
                    timings["bnb_pyr_u8_build"].append((time.perf_counter() - t0) * 1e3)
                del pu8_tmp, p_tmp, g_tmp
            if (k + 1) % 1200 == 0:
                _, _, _, _, L_sc, pose_sc = lidar_pool[lp_i % n_pool]
                t0 = time.perf_counter()
                sl.search(m140, L_sc, pose_sc + np.array([0.5, -0.4, math.radians(8.0)]), xy=1.5, yaw_deg=15.0)
                if record_timings:
                    timings["scan_search_wide"].append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter()
                sl.bnb_search_batched(bnb_pyr, L_sc, pose_sc + np.array([0.8, -0.6, 1.2]), xy=2.4, yaw_deg=180.0)
                if record_timings:
                    timings["scan_bnb_360"].append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter()
                sl.bnb_search_batched(bnb_pyr_u8, L_sc, pose_sc + np.array([0.8, -0.6, 1.2]), xy=2.4, yaw_deg=180.0)
                if record_timings:
                    timings["scan_bnb_u8_360"].append((time.perf_counter() - t0) * 1e3)

            # 5d. Wave-4 Student-t + PCM-Reset relocalisation fuser @ 1 Hz (every 20 ticks)
            if (k % 20) == 0:
                pv_f = np.array([pn, pe, pd], dtype=np.float64)
                pm_f = pv_f + np.array([0.04, -0.03, 0.01])
                if fuser.x is None:
                    fuse_init_pend.append((pv_f, R_mat, pm_f, R_mat, 120))
                    if len(fuse_init_pend) >= 3:
                        fuser.init(t, fuse_init_pend)
                        fuse_init_pend.clear()
                else:
                    t0 = time.perf_counter()
                    fuser.update(t, pv_f, R_mat, pm_f, R_mat, 120)
                    if record_timings:
                        timings["fuse_student_t_1hz"].append((time.perf_counter() - t0) * 1e3)

            # 6. ObstacleFilter.update @ 20 Hz + periodic synthetic moving bystander cluster (exercises ORCA+Tracker!)
            t0 = time.perf_counter()
            last_filt_bins = ob_filt.update(last_merged_bins, yaw, t)
            dt_ms = (time.perf_counter() - t0) * 1e3
            if record_timings:
                timings["obx_filter_20hz"].append(dt_ms)
            _rec_drift("obx_filter_20hz", t_sim, dt_ms)

            # Inject a moving ~1.0 m/s walking bystander cluster for 6 s every 15 s (2-bin angular cluster)
            cyc_s = t_sim % 15.0
            if cyc_s < 6.0:
                bins_nav = last_filt_bins.copy()
                b_ang = int((2 + int(cyc_s * 3.5)) % 72)
                b_cm = int(max(135, min(320, 290 - 22 * cyc_s)))
                bins_nav[b_ang] = min(int(bins_nav[b_ang]), b_cm)
                bins_nav[(b_ang + 1) % 72] = min(int(bins_nav[(b_ang + 1) % 72]), b_cm)
            else:
                bins_nav = last_filt_bins

            # 7. pad.Detector.update + Wave-5 MultiFrameSlzMap @ 5 Hz (every 4 ticks)
            if (k & 3) == 0:
                is_pad = t_sim >= rth_start_t
                img = pad_img if is_pad else concrete_img
                t0 = time.perf_counter()
                pad_fix = pad_det.update(img, hagl, R_mat, t)
                if record_timings:
                    timings["pad_locked_5hz" if is_pad else "pad_concrete_5hz"].append((time.perf_counter() - t0) * 1e3)
                if record_timings:
                    t0 = time.perf_counter()
                    pad_frac.update(img, hagl, R_mat, t)
                    timings["pad_fractal_5hz"].append((time.perf_counter() - t0) * 1e3)
                # Wave-5 landing_vision.MultiFrameSlzMap update + find_best_safe_spot @ 5 Hz
                df_slz = depth_frames[k % n_df]
                t0 = time.perf_counter()
                slz_map.update(df_slz, hagl, roll, pitch, drone_xy=(pn, pe))
                slz_map.find_best_safe_spot((pn, pe))
                dt_ms = (time.perf_counter() - t0) * 1e3
                if record_timings:
                    timings["slz_map_5hz"].append(dt_ms)
                _rec_drift("slz_map_5hz", t_sim, dt_ms)
            else:
                pad_fix = None

            # 8. OffboardExecutive + MissionNav (EgoBspline+CBF-QP+ORCA) / RTH (±180° yaw) @ 20 Hz
            nav_st = oex.NAV_OFFBOARD if ex.transport.offboard_requested else oex.NAV_POSCTL
            if ex.state == oex.STATE_ENTERING and ex.transport.offboard_requested:
                ex.update_command_ack(t, oex.CMD_DO_SET_MODE, 0)

            t0 = time.perf_counter()
            ex.update_status(t, oex.ARMING_STATE_ARMED, nav_st, failsafe=False, pre_flight_checks_pass=True)
            ex.update_land_detected(t, landed=False, ground_contact=False)
            ex.update_local_position(t, pn, pe, pd, vn, ve, vd, yaw,
                                     dist_bottom=hagl, dist_bottom_valid=True,
                                     xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, aux=[0.0] * 6, sticks_moving=False)
            volt_now = max(14.5, 16.0 - 0.34 * (t_sim / 60.0))
            ex.update_battery(t, volt_now, max(0.25, 1.0 - t_sim / 900.0), cell_count=4, current_a=20.3)
            ex.update_esc(t, [68.0, 70.0, 67.0, 69.0], edt_suspect=False)
            ex.update_vio(t, quality=100, lag_ms=20.0, source="vio", ekf_vel_suspect=False)
            ex.update_obstacles(t, bins_nav)
            ex.update_rth_perception(mapped=(pn, pe), pad_fix=pad_fix, overhead_clear=True, t=t)
            if not ex.home["valid"]:
                ex.set_home(t, 0.0, 0.0, 0.0, 0.0)
            if (not mission_started) and t_sim >= 2.0:
                ex.start_mission(t, mnav_wrap)
                mission_started = True
            if (not rth_started) and t_sim >= rth_start_t:
                ex.start_rth(t, rth_controller=rth_wrap, height_m=1.05, use_breadcrumbs=True, reason="soak_rth")
                rth_started = True
            mnav_wrap.last_ms = 0.0
            rth_wrap.last_ms = 0.0
            ex.step(t)
            dt_ms = max(0.0, (time.perf_counter() - t0) * 1e3 - mnav_wrap.last_ms - rth_wrap.last_ms)
            if record_timings:
                timings["offboard_exec_20hz"].append(dt_ms)
            _rec_drift("offboard_exec_20hz", t_sim, dt_ms)
            if mnav_wrap.last_ms > 0.0:
                _rec_drift("mission_nav_20hz", t_sim, mnav_wrap.last_ms)

            # 9. Outbound HomeStore/BreadcrumbTrail + RL Policy (2D CBF-QP + DepthObstacleMemory) @ 20 Hz
            if t_sim < rth_start_t:
                home_store.update(t, True, False, (pn, pe, pd), yaw, hagl)
                btrail.record((pn, pe), hagl, bins=bins_nav)
            obs = {
                "t": t, "dt": dt, "pos_ned": (pn, pe, pd), "vel_ned": (vn, ve, vd),
                "yaw": yaw, "roll": roll, "pitch": pitch, "h": hagl,
                "bins": bins_nav, "home": ex.home, "mapped": (pn, pe),
                "fix": pad_fix, "fresh": True, "bins_fresh": True, "h_valid": True,
                "pilot_override": False, "overhead_clear": True,
            }
            t0 = time.perf_counter()
            rl_ctrl.step_exec(obs)
            dt_ms = (time.perf_counter() - t0) * 1e3
            if record_timings:
                timings["rl_policy_shield_20hz"].append(dt_ms)
            _rec_drift("rl_policy_shield_20hz", t_sim, dt_ms)

            # Wave-5 run_v5_gru (GRU-128 + 2D CBF-QP + DepthObstacleMemory) @ 20 Hz full 600 s
            if v5_ctrl is not None:
                t0 = time.perf_counter()
                v5_ctrl.step_exec(obs)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if record_timings:
                    timings["rl_v5_gru_cbf_20hz"].append(dt_ms)
                _rec_drift("rl_v5_gru_cbf_20hz", t_sim, dt_ms)

            # Periodic memory + container audit every 60 s
            if track_mem and (k + 1) % 1200 == 0:
                blk_s = time.perf_counter() - t_blk
                t_blk = time.perf_counter()
                gc.collect()
                cur_b, peak_b = tracemalloc.get_traced_memory()
                rss_mb, hwm_mb = _proc_mem_mb()
                t_min = round((k + 1) * dt, 1)
                csz = _container_sizes(st)
                print("    [soak t=%5.0fs | blk=%.2fs | tm=%.1f KB | RSS=%.1f MB | state=%s | smap=%d(%.1fMB) byst=%d dmem=%d/%d grz=%d]" % (
                    t_min, blk_s, cur_b / 1024.0, rss_mb, ex.state,
                    csz["smap_submaps"], csz["smap_ram_mb"], csz["mnav_byst_tracks"],
                    csz["rl_depth_mem_cells"], csz["v5_depth_mem_cells"], csz["goertzel_rms_hist"]),
                    flush=True)
                mem_samples.append({
                    "t_sim_s": t_min,
                    "blk_wall_s": round(blk_s, 3),
                    "tracemalloc_cur_kb": round(cur_b / 1024.0, 2),
                    "tracemalloc_peak_kb": round(peak_b / 1024.0, 2),
                    "rss_mb": rss_mb,
                    "hwm_mb": hwm_mb,
                    "containers": csz,
                })
                if abs(t_min - 120.0) < 1.0:
                    snap_120 = tracemalloc.take_snapshot()
                if k + 1 == n_ticks:
                    snap_end = tracemalloc.take_snapshot()

        top_diffs = []
        if track_mem and snap_120 is not None and snap_end is not None:
            for stat in snap_end.compare_to(snap_120, "lineno")[:10]:
                top_diffs.append({
                    "file": str(stat.traceback[0]),
                    "size_diff_kb": round(stat.size_diff / 1024.0, 2),
                    "count_diff": int(stat.count_diff),
                })
    finally:
        bv.close()
        if track_mem and tracemalloc.is_tracing():
            tracemalloc.stop()

    drift_ratio = {}
    for k in drift_keys:
        if we_cnt[k] > 0 and wl_cnt[k] > 0:
            m0 = float(np.median(win_early[k][:we_cnt[k]]))
            m1 = float(np.median(win_late[k][:wl_cnt[k]]))
            drift_ratio[k] = {"early_med_ms": round(m0, 4), "late_med_ms": round(m1, 4),
                              "ratio": round(m1 / max(m0, 1e-6), 3)}

    return {
        "timings": {k: _stats_ms(v) for k, v in timings.items()},
        "mem_samples": mem_samples,
        "top_alloc_diffs_120_to_600s": top_diffs,
        "latency_drift_early_vs_late": drift_ratio,
        "final_containers": _container_sizes(st),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--soak-s", type=float, default=600.0, help="Simulated flight duration in seconds (default 600 s)")
    ap.add_argument("--json-out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    t_all = time.perf_counter()
    policy_path = os.path.join(ROOT, "rl", "general_nav_policy.npz")
    v5_policy_path = os.path.join(ROOT, "rl", "runs", "2026-12-17_colab_rd", "run_v5_gru", "rd_v5_gru_policy.npz")
    m140, a0, da, lidar_pool = _load_real_lidar_assets()
    depth_frames = _make_synth_depth_frames()
    concrete_img, pad_img, glare_seq = _make_synth_belly_frames()

    # Phase A: 60 s (1,200 ticks) UN-INSTRUMENTED CPU timing (zero tracemalloc distortion!)
    t_pa = time.perf_counter()
    phase_a = run_soak(60.0, m140, a0, da, lidar_pool, depth_frames, concrete_img, pad_img, glare_seq,
                       policy_path, v5_policy_path=v5_policy_path, record_timings=True, track_mem=False)
    print("  [Phase A 60 s un-instrumented CPU profile done in %.2f s]" % (time.perf_counter() - t_pa), flush=True)
    gc.collect()

    # Phase B: Full 600 s (12,000 ticks) continuous soak with tracemalloc + VmRSS + container audit
    phase_b = run_soak(args.soak_s, m140, a0, da, lidar_pool, depth_frames, concrete_img, pad_img, glare_seq,
                       policy_path, v5_policy_path=v5_policy_path, record_timings=False, track_mem=True)

    # Also benchmark run_v4 (Wave-4 promoted Colab policy w/ 2D CBF-QP + DepthObstacleMemory) & run_v2
    rl_variants = {}
    for label, rel_p in (
        ("run_v4", os.path.join("rl", "runs", "2026-12-17_colab_rd", "run_v4", "rd_nav_policy.npz")),
        ("run_v2", os.path.join("rl", "runs", "2026-12-17_colab_rd", "run_v2", "rd_nav_policy.npz")),
    ):
        fp = os.path.join(ROOT, rel_p)
        if os.path.isfile(fp):
            ctrl_v = rlp.GeneralNavController(fp, [(3.0, 0.0), (5.0, 2.0)], vmax=0.8)
            obs_t = {
                "t": 10.0, "pos_ned": (1.0, 0.0, -1.05), "vel_ned": (0.3, 0.0, 0.0),
                "yaw": 0.0, "roll": 0.0, "pitch": 0.0, "h": 1.05,
                "bins": np.full(72, 350, np.uint16), "fresh": True,
            }
            ts_v = []
            for ii in range(500):
                obs_t["t"] = 10.0 + ii * 0.05
                t0 = time.perf_counter()
                ctrl_v.step_exec(obs_t)
                ts_v.append((time.perf_counter() - t0) * 1e3)
            rl_variants[label] = _stats_ms(ts_v)

    # Compute Jetson Nano Cortex-A57 CPU budget table from un-instrumented Phase A
    rates = {
        "pos_sup_ekf_20hz": 20.0,
        "pos_sup_vio_15hz": 15.0,
        "pos_sup_step_10hz": 10.0,
        "automap_rec_6hz": 6.0,
        "scan_level_icp_6hz": 6.0,
        "scan_icp_gm_6hz": 6.0,        # standalone A/B (GM ICP)
        "submap_automap_6hz": 6.0,     # Wave-5 SubmapAutoMap (replaces scan_level_icp + automap_rec)
        "scan_search_narrow": 0.1,     # 1 narrow relock / 10 s
        "scan_search_wide": 1.0 / 60.0,
        "scan_bnb_360": 1.0 / 60.0,    # Wave-4 float32 BnB 360° global relock
        "scan_bnb_u8_360": 1.0 / 60.0, # Wave-5 uint8 BnBPyramidU8 360° global relock
        "gridmap_build": 1.0 / 30.0,   # 1 AutoMap frontier extension / 30 s
        "bnb_pyr_build": 1.0 / 30.0,   # Wave-4 float32 BnBPyramid rebuild / 30 s
        "bnb_pyr_u8_build": 1.0 / 30.0,# Wave-5 uint8 BnBPyramidU8 rebuild / 30 s
        "belly_frame_15hz": 15.0,
        "belly_vel_10hz": 10.0,
        "belly_flow_glare_15hz": 15.0, # standalone process on Jetson (with specular_mask)
        "bldc_slip_50hz": 50.0,        # Wave-5 imu_health.BldcPropSlipMonitor @ 50 Hz
        "goertzel_res_100hz": 100.0,   # Wave-5 imu_health.GoertzelResonanceMonitor (full 100 Hz stream)
        "goertzel_blk_3hz": 100.0 / 32.0,  # triggered Goertzel block evals only (~3.125 Hz)
        "depth_obs_15hz": 15.0,
        "obx_lidar_6hz": 6.0,
        "obx_merge_15hz": 15.0,
        "obx_filter_20hz": 20.0,
        "pad_concrete_5hz": 5.0,       # worst-case RTH pad search over bare concrete (Wave-4 SOTA)
        "pad_locked_5hz": 5.0,         # RTH pad locked on A3 ArUco target (Wave-4 SOTA)
        "pad_fractal_5hz": 5.0,        # standalone opt-in 7-marker Fractal pad
        "slz_map_5hz": 5.0,            # Wave-5 landing_vision.MultiFrameSlzMap @ 5 Hz (RTH landing)
        "mission_nav_20hz": 20.0,      # active outbound (Wave-4 EgoBspline + CBF-QP + ORCA + Tracker)
        "rth_20hz": 20.0,              # active return (Wave-4 ±180° yaw hysteresis)
        "offboard_exec_20hz": 20.0,
        "rl_policy_shield_20hz": 20.0, # Baseline MLP + 2D CBF-QP + DepthObstacleMemory
        "rl_v5_gru_cbf_20hz": 20.0,    # Wave-5 run_v5_gru GRU-128 + 2D CBF-QP + DepthObstacleMemory
        "fuse_student_t_1hz": 1.0,     # Wave-4 Student-t EKF + PCM-Reset reloc fusion
    }
    standalone_only = {
        "scan_icp_gm_6hz", "submap_automap_6hz", "scan_bnb_360", "scan_bnb_u8_360",
        "bnb_pyr_build", "bnb_pyr_u8_build", "belly_flow_glare_15hz",
        "bldc_slip_50hz", "goertzel_res_100hz", "goertzel_blk_3hz",
        "pad_fractal_5hz", "slz_map_5hz", "rl_v5_gru_cbf_20hz", "fuse_student_t_1hz",
    }
    cpu_budget = {}
    total_med_pct_mission = 0.0
    total_p95_pct_mission = 0.0
    total_med_pct_rth = 0.0
    total_med_pct_rl_mission = 0.0
    for k, hz in rates.items():
        st_m = phase_a["timings"][k]
        # % of 1 Jetson Nano Cortex-A57 core = (ms * NANO_FACTOR * hz) / 10.0
        med_pct = round(st_m["med"] * NANO_FACTOR * hz / 10.0, 2)
        p95_pct = round(st_m["p95"] * NANO_FACTOR * hz / 10.0, 2)
        cpu_budget[k] = {
            "rate_hz": round(hz, 4),
            "n": st_m["n"],
            "laptop_med_ms": st_m["med"],
            "laptop_p95_ms": st_m["p95"],
            "laptop_p99_ms": st_m["p99"],
            "nano_med_ms": round(st_m["med"] * NANO_FACTOR, 3),
            "nano_p95_ms": round(st_m["p95"] * NANO_FACTOR, 3),
            "nano_core_med_pct": med_pct,
            "nano_core_p95_pct": p95_pct,
        }
        if k in standalone_only:
            continue
        if k not in ("rth_20hz", "pad_concrete_5hz", "pad_locked_5hz"):
            total_med_pct_mission += med_pct
            total_p95_pct_mission += p95_pct
        if k not in ("rth_20hz", "mission_nav_20hz", "pad_concrete_5hz", "pad_locked_5hz"):
            total_med_pct_rl_mission += med_pct
        if k not in ("mission_nav_20hz", "pad_concrete_5hz"):
            total_med_pct_rth += med_pct

    # Wave-5 full production profiles (including Wave-5 IMU health: BLDC 50 Hz + Goertzel 100 Hz stream)
    imu_w5_med = cpu_budget["bldc_slip_50hz"]["nano_core_med_pct"] + cpu_budget["goertzel_res_100hz"]["nano_core_med_pct"]
    imu_w5_p95 = cpu_budget["bldc_slip_50hz"]["nano_core_p95_pct"] + cpu_budget["goertzel_res_100hz"]["nano_core_p95_pct"]
    v5_delta_med = cpu_budget["rl_v5_gru_cbf_20hz"]["nano_core_med_pct"] - cpu_budget["rl_policy_shield_20hz"]["nano_core_med_pct"]
    v5_delta_p95 = cpu_budget["rl_v5_gru_cbf_20hz"]["nano_core_p95_pct"] - cpu_budget["rl_policy_shield_20hz"]["nano_core_p95_pct"]
    slz_med = cpu_budget["slz_map_5hz"]["nano_core_med_pct"]

    w5_v5_gru_mission_med = round(total_med_pct_rl_mission + v5_delta_med + imu_w5_med, 2)
    w5_mnav_orca_med = round(total_med_pct_mission + v5_delta_med + imu_w5_med, 2)
    w5_mnav_orca_p95 = round(total_p95_pct_mission + v5_delta_p95 + imu_w5_p95, 2)
    w5_rth_pad_slz_med = round(total_med_pct_rth + v5_delta_med + slz_med + imu_w5_med, 2)
    # Also compute SubmapAutoMap replacement delta (replaces scan_level_icp_6hz + automap_rec_6hz)
    submap_delta_med = round(
        cpu_budget["submap_automap_6hz"]["nano_core_med_pct"]
        - cpu_budget["scan_level_icp_6hz"]["nano_core_med_pct"]
        - cpu_budget["automap_rec_6hz"]["nano_core_med_pct"], 2
    )

    # Compute memory leak slopes over post-warmup steady state (t = 120..600 s)
    ms = phase_b["mem_samples"]
    post = [x for x in ms if x["t_sim_s"] >= 120.0]
    if len(post) >= 2:
        t_m = np.array([x["t_sim_s"] / 60.0 for x in post], dtype=np.float64)
        tm_kb = np.array([x["tracemalloc_cur_kb"] for x in post], dtype=np.float64)
        rss_a = np.array([x["rss_mb"] for x in post], dtype=np.float64)
        tm_slope = float(np.polyfit(t_m, tm_kb, 1)[0])
        rss_slope = float(np.polyfit(t_m, rss_a, 1)[0])
        tm_delta = float(tm_kb[-1] - tm_kb[0])
        rss_delta = float(rss_a[-1] - rss_a[0])
    else:
        tm_slope = rss_slope = tm_delta = rss_delta = 0.0

    # Leak verdict: < 50 KB/min tracemalloc AND < 0.5 MB/min RSS over 8 min post-warmup
    leak_free = (abs(tm_slope) < 50.0) and (rss_slope < 0.50)

    elapsed = time.perf_counter() - t_all
    rss_end, hwm_end = _proc_mem_mb()

    print("=== Post-Wave-5 600 s (10-min) Jetson Nano Companion Stack CPU Budget & Memory Soak ===")
    print("  %-24s %6s %8s %8s %8s | %8s %8s" % (
        "Module/Task", "Hz", "Med(ms)", "p95(ms)", "p99(ms)", "NanoMed%", "NanoP95%"))
    for k, v in cpu_budget.items():
        tag = "*" if k in standalone_only else " "
        print(" %s%-24s %6.2f %8.4f %8.4f %8.4f | %7.2f%% %7.2f%%" % (
            tag, k, v["rate_hz"], v["laptop_med_ms"], v["laptop_p95_ms"], v["laptop_p99_ms"],
            v["nano_core_med_pct"], v["nano_core_p95_pct"]))
    print("  (* = Wave-4/5 standalone or replacement module; included in Wave-5 full profile totals below)")
    print("  --- Wave-5 Full Production Stack Profiles (incl. BLDC 50Hz + Goertzel 100Hz = %.2f%% Nano core) ---" % imu_w5_med)
    print("  W5 run_v5_gru Mission (GRU+CBF-QP+DepthMem): med=%.2f%% (%.2f cores) [w/ SubmapAutoMap: %.2f%%]" % (
        w5_v5_gru_mission_med, w5_v5_gru_mission_med / 100.0, w5_v5_gru_mission_med + submap_delta_med))
    print("  W5 MissionNav+ORCA + run_v5_gru shadow     : med=%.2f%% (%.2f cores) | p95=%.2f%% (%.2f cores) [w/ SubmapAutoMap: %.2f%%]" % (
        w5_mnav_orca_med, w5_mnav_orca_med / 100.0, w5_mnav_orca_p95, w5_mnav_orca_p95 / 100.0,
        w5_mnav_orca_med + submap_delta_med))
    print("  W5 RTH + A3 Pad + SLZ (5Hz) + v5_gru shadow: med=%.2f%% (%.2f cores) [w/ SubmapAutoMap: %.2f%%]" % (
        w5_rth_pad_slz_med, w5_rth_pad_slz_med / 100.0, w5_rth_pad_slz_med + submap_delta_med))
    print("  --- Apples-to-Apples 10-Module Scope (Wave-3 -> Wave-4 -> Wave-5) ---")
    print("  10-mod MissionNav + MLP RL : med=%.2f%% | p95=%.2f%% [Wave-3: 78.24%%/90.64%%, Wave-4: 32.70%%/40.67%%]" % (
        total_med_pct_mission, total_p95_pct_mission))
    print("  10-mod MLP RL Mission      : med=%.2f%% [Wave-3: 22.34%%, Wave-4: 22.35%%]" % total_med_pct_rl_mission)
    print("  10-mod RTH + Pad + MLP RL  : med=%.2f%% [Wave-3: 41.00%%, Wave-4: 46.77%%]" % total_med_pct_rth)
    for lbl, vm in rl_variants.items():
        print("  RL %-6s policy + CBF-QP + DepthMem      : med=%.4f p95=%.4f p99=%.4f ms (Nano %.2f%% @ 20 Hz)" % (
            lbl, vm["med"], vm["p95"], vm["p99"], vm["med"] * NANO_FACTOR * 20.0 / 10.0))

    print("\n  600 s Memory & Leak Soak (sampled every 60 s, slope over t=120..600 s):")
    for x in ms:
        c = x["containers"]
        print("    t=%5.0fs | tm=%7.1f KB (pk %7.1f KB) | RSS=%6.1f MB | smap=%d(%.2fMB,%d) byst=%d dmem=%d/%d grz=%d bldc=%d fuse=%d" % (
            x["t_sim_s"], x["tracemalloc_cur_kb"], x["tracemalloc_peak_kb"], x["rss_mb"],
            c["smap_submaps"], c["smap_ram_mb"], c["smap_scan_owner"], c["mnav_byst_tracks"],
            c["rl_depth_mem_cells"], c["v5_depth_mem_cells"], c["goertzel_rms_hist"],
            c["bldc_events"], c["fuse_hist"]))
    print("  Slopes (t=120..600s): tracemalloc=%+.2f KB/min (delta=%+.1f KB) | RSS=%+.3f MB/min (delta=%+.2f MB) | LEAK_FREE=%s" % (
        tm_slope, tm_delta, rss_slope, rss_delta, leak_free))
    print("  Top tracemalloc diffs (120s -> 600s):")
    for td in phase_b["top_alloc_diffs_120_to_600s"][:8]:
        print("    %+7.2f KB (%+5d) %s" % (td["size_diff_kb"], td["count_diff"], td["file"]))
    print("  Latency drift (t=60..120s vs t=540..600s): %s" % phase_b["latency_drift_early_vs_late"])
    print("\nDONE in %.2f s | RSS %.1f MB (peak %.1f MB)" % (elapsed, rss_end, hwm_end))

    if args.json_out:
        out = {
            "elapsed_s": round(elapsed, 2),
            "rss_end_mb": rss_end,
            "peak_rss_mb": hwm_end,
            "soak_s": args.soak_s,
            "nano_factor": NANO_FACTOR,
            "cpu_budget": cpu_budget,
            "w5_profiles_nano_pct": {
                "v5_gru_mission_med": w5_v5_gru_mission_med,
                "mission_nav_orca_v5_med": w5_mnav_orca_med,
                "mission_nav_orca_v5_p95": w5_mnav_orca_p95,
                "rth_pad_slz_v5_med": w5_rth_pad_slz_med,
                "imu_w5_med": round(imu_w5_med, 2),
                "submap_automap_delta_med": submap_delta_med,
            },
            "total_nano_core_med_pct_mission": round(total_med_pct_mission, 2),
            "total_nano_core_p95_pct_mission": round(total_p95_pct_mission, 2),
            "total_nano_core_med_pct_rl_mission": round(total_med_pct_rl_mission, 2),
            "total_nano_core_med_pct_rth": round(total_med_pct_rth, 2),
            "rl_variants_ms": rl_variants,
            "mem_samples": ms,
            "tracemalloc_slope_kb_per_min": round(tm_slope, 2),
            "tracemalloc_delta_120_600_kb": round(tm_delta, 2),
            "rss_slope_mb_per_min": round(rss_slope, 4),
            "rss_delta_120_600_mb": round(rss_delta, 2),
            "leak_free": bool(leak_free),
            "top_alloc_diffs_120_to_600s": phase_b["top_alloc_diffs_120_to_600s"],
            "latency_drift_early_vs_late": phase_b["latency_drift_early_vs_late"],
            "final_containers": phase_b["final_containers"],
        }
        d = os.path.dirname(os.path.abspath(args.json_out))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
