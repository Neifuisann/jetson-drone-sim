#!/usr/bin/env python3
"""SITL fault injector for testing pos_supervisor.py vs old vio_px4.py vs EV-off.

Subscribes to /ov_msckf/poseimu, /ov_msckf/points_{msckf,slam}, /scan, and /sim/ground_truth/odom,
and republishes them on /fault/poseimu, /fault/points_{msckf,slam}, and /fault/scan with
deterministic, seeded faults timed from take-off (truth z > z0 + 0.5 m).

Usage:
  source scripts/env.sh
  python3 scripts/ev_fault_inject.py --seed 1 --drift "0.03 2.0 0.06" \
      --vio-jumps "22:0.8:0,58:1.2:90,71:1.5:180" \
      --vio-drop "85-92" --lidar-drop "10-18,88-94" --corridor "65-77"

Realism-suite fault extensions (Modes 1, 2, 3, 5, 6):
  --of-alias "A-B:vx:vy:q[:ramp_s][,...]"
                       Mode 1 (log25): inject wrong-sign high-quality (q=80..115) optical-flow
                       aliasing into PX4 EKF2 via /fmu/in/sensor_optical_flow (single-instance uORB
                       instance 0 consumed by VehicleOpticalFlow -> EKF2). vx, vy are body-FRD m/s
                       (default --of-alias-mode override, or add to add onto truth). Default onset
                       ramp --of-ramp-s 1.0 s sweeps from true velocity into aliased velocity so
                       EKF2's 3-sigma gate is dragged smoothly like log25.
  --lidar-jitter-m M   Mode 2 (log26 hover_calm): per-scan coherent 2D rigid scan shift N(0, M^2)
                       (plus 0.15*M per-beam noise) so ICP pose genuinely jitters by ~M (e.g. 0.06 m).
  --lidar-offset-relock "T:dx:dy[:drop_s][,...]"
                       Mode 2 (log26 hover_calm): drops /fault/scan for drop_s (default 2.5 s >
                       lidar_relock_gap_s=2.0 s) starting at T s, then shifts all subsequent scans
                       by map/ENU (dx, dy) so lidar relocks with corr_m ~ hypot(dx, dy) (e.g. 0.4 m).
  --lidar-clutter "A-B:frac[,...]"
                       Mode 3 (log26 corridor clutter): replaces frac (e.g. 0.25-0.35) of valid scan
                       beams with unmapped dynamic clutter returns >= 0.55 m off real walls
                       (yielding ICP inlier fraction 0.52..0.74).
  --bystander-walk "A-B:r0:r1:deg_center:deg_half[,...]"
                       Flight #7 (log27 t=31-35 s): moving-bystander rear-arc scan fault sweeping
                       range linearly r0 -> r1 m over [A, B] s across deg_center +- deg_half deg
                       in lidar FLU frame (e.g. "31-35:2.06:8.01:180:20"), occluding farther returns.
  --vio-freeze "A-B[,...]"
                       Mode 5: freezes /fault/poseimu position & attitude at the pre-freeze pose
                       while keeping header.stamp advancing (composable with --points-drop "A-B"
                       for 4-8 s VIO feature dips).
  --vio-delay-ms D --vio-delay-jitter-ms J
                       Mode 6 (log26 EV_vel ~250 ms lag): FIFO monotonic buffer delaying
                       /fault/poseimu and /fault/points_{msckf,slam} publication by D +- J ms
                       (e.g. 160 +- 30 ms) while preserving original camera exposure header.stamp
                       (matching Jetson Nano OpenVINS latency -> ~250 ms midpoint lag).

Why each default is what it is:
  timed from take-off  flight-profile phases (push, 360 yaw, corridor, restart) also start at
                       take-off, so faults land on the exact intended flight phase regardless of
                       how long Gazebo / OpenVINS took to initialise.
  --vio-jumps T:D[:A]  permanent horizontal step of D m at azimuth A deg injected at T s after
                       take-off (models loop-closure or re-init jumps of 0.5-1.5 m).
  --vio-yaw-jumps T:DEG  permanent yaw step of DEG deg around world Z at T s after take-off.
  --vio-yaw-ramps A-B:R  yaw drift ramp at R deg/s over [A, B] s after take-off.
  --drop-points        also drop /fault/points_{msckf,slam} whenever --vio-drop is active.
  --points-drop A-B    drop /fault/points_{msckf,slam} during [A, B] s after take-off.
  --corridor A-B       replaces /scan beams with two parallel walls (body-fixed +-2 m, or
                       --corridor-mode world-room for world-fixed y=+-6.9 m matching map1_slam).
  --corridor-narrow A-B[:W[:YAW]]
                       world-fixed parallel walls at +-W m (default 2.0) rotated by YAW deg.
  --drift "S Y RW"     same real-like VIO drift model as scripts/vio_drift.py (3 % scale,
                       2 deg/min yaw, 0.06 m/sqrt(s) random walk).
"""
import argparse
import collections
import math
import sys

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan, PointCloud2
    _HAS_ROS = True
except ImportError:
    _HAS_ROS = False

try:
    from px4_msgs.msg import SensorOpticalFlow, VehicleLocalPosition
    _HAS_PX4_MSGS = True
except ImportError:
    SensorOpticalFlow = None
    VehicleLocalPosition = None
    _HAS_PX4_MSGS = False


# ---- Spec parsers (pure Python, unit-testable without ROS) ----------------------------------------

def parse_windows(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = part.split("-", 1)
        out.append((float(a), float(b)))
    return out


def parse_jumps(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        t_j = float(toks[0])
        mag = float(toks[1])
        ang = math.radians(float(toks[2])) if len(toks) > 2 else 0.0
        out.append((t_j, mag * math.cos(ang), mag * math.sin(ang), mag))
    return sorted(out, key=lambda x: x[0])


def parse_yaw_jumps(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        out.append((float(toks[0]), math.radians(float(toks[1])), float(toks[1])))
    return sorted(out, key=lambda x: x[0])


def parse_yaw_ramps(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        win, rate = part.split(":", 1)
        a, b = win.split("-", 1)
        out.append((float(a), float(b), math.radians(float(rate))))
    return out


def parse_narrow_corridors(spec):
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        a, b = toks[0].split("-", 1)
        w = float(toks[1]) if len(toks) > 1 and toks[1] else 2.0
        yaw = math.radians(float(toks[2])) if len(toks) > 2 and toks[2] else 0.0
        out.append((float(a), float(b), w, yaw))
    return out


def parse_of_alias(spec):
    """Parse 'A-B:vx_bias:vy_bias:q[:ramp_s][,...]' -> [(a, b, vx, vy, q, ramp_opt), ...]."""
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        if len(toks) < 4:
            raise ValueError("--of-alias expects 'A-B:vx:vy:q[:ramp_s]', got %r" % part)
        a, b = toks[0].split("-", 1)
        vx = float(toks[1])
        vy = float(toks[2])
        q = int(max(0, min(255, round(float(toks[3])))))
        ramp = float(toks[4]) if len(toks) > 4 and toks[4] != "" else None
        out.append((float(a), float(b), vx, vy, q, ramp))
    return out


def parse_lidar_offset_relocks(spec, default_drop_s=2.5):
    """Parse 'T:dx:dy[:drop_s][,...]' -> sorted [(t, dx_map, dy_map, drop_s), ...]."""
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        if len(toks) < 3:
            raise ValueError("--lidar-offset-relock expects 'T:dx:dy[:drop_s]', got %r" % part)
        t_s = float(toks[0])
        dx = float(toks[1])
        dy = float(toks[2])
        drop_s = float(toks[3]) if len(toks) > 3 and toks[3] != "" else float(default_drop_s)
        out.append((t_s, dx, dy, max(0.0, drop_s)))
    return sorted(out, key=lambda x: x[0])


def parse_lidar_clutter(spec):
    """Parse 'A-B:frac[,...]' -> [(a, b, frac), ...]."""
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        if len(toks) < 2:
            raise ValueError("--lidar-clutter expects 'A-B:frac', got %r" % part)
        a, b = toks[0].split("-", 1)
        frac = max(0.0, min(0.95, float(toks[1])))
        out.append((float(a), float(b), frac))
    return out


def parse_bystander_walks(spec):
    """Parse 'A-B:r0:r1:deg_center:deg_half[,...]' -> [(a, b, r0, r1, center_rad, half_rad), ...]."""
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        if len(toks) < 5:
            raise ValueError("--bystander-walk expects 'A-B:r0:r1:deg_center:deg_half', got %r" % part)
        a, b = toks[0].split("-", 1)
        r0 = float(toks[1])
        r1 = float(toks[2])
        center_rad = math.radians(float(toks[3]))
        half_rad = max(0.0, math.radians(float(toks[4])))
        out.append((float(a), float(b), r0, r1, center_rad, half_rad))
    return out


def in_any(t, windows):
    for a, b in windows:
        if a <= t <= b:
            return True
    return False


# ---- Optical flow aliasing helpers (verified against PX4 EKF2.cpp:2562 & optical_flow_control.cpp) ----

def compute_of_alias_vel(rt, alias_specs, true_v_frd=(0.0, 0.0), mode="override", default_ramp_s=1.0):
    """Return (vx_body_frd, vy_body_frd, quality) if an --of-alias window is active at rt, else None."""
    if rt < 0.0 or not alias_specs:
        return None
    tvx, tvy = float(true_v_frd[0]), float(true_v_frd[1])
    for a, b, vx_spec, vy_spec, q, ramp_opt in alias_specs:
        if a <= rt <= b:
            target_vx = vx_spec if mode == "override" else (tvx + vx_spec)
            target_vy = vy_spec if mode == "override" else (tvy + vy_spec)
            ramp_s = float(default_ramp_s) if ramp_opt is None else max(0.0, float(ramp_opt))
            if ramp_s > 1e-6 and (rt - a) < ramp_s:
                u = max(0.0, min(1.0, (rt - a) / ramp_s))
                vx_out = tvx + u * (target_vx - tvx)
                vy_out = tvy + u * (target_vy - tvy)
            else:
                vx_out, vy_out = target_vx, target_vy
            return (float(vx_out), float(vy_out), int(q))
    return None


def build_of_sample(vx_body, vy_body, hagl, dt_s, quality, gyro_frd=(0.0, 0.0, 0.0),
                    cos_tilt=1.0, stamp_us=0, device_id=0x00410005):
    """Build exact PX4 SensorOpticalFlow field dict for desired body-FRD velocity (vx_body, vy_body).

    Verified directly against PX4 v1.18 source:
      EKF2.cpp:2562-2563:
        flow_rate = (-pixel_flow[0], -pixel_flow[1]) / dt
        gyro_rate = (-delta_angle[0], -delta_angle[1], -delta_angle[2]) / dt
      optical_flow_control.cpp:108,142-143 & optical_flow_fusion.cpp:198:
        flow_compensated = flow_rate - gyro_rate.xy
        vel_body_x = -flow_compensated(1) * range = +(pixel_flow[1] - delta_angle[1]) * range / dt
        vel_body_y = +flow_compensated(0) * range = (-pixel_flow[0] + delta_angle[0]) * range / dt
    Therefore (SENS_FLOW_ROT = 0, SENS_FLOW_SCALE = 1.0):
      pixel_flow[0] = -(vy_body / range) * dt + gx * dt
      pixel_flow[1] = +(vx_body / range) * dt + gy * dt
    Adding gx*dt, gy*dt to both pixel_flow and delta_angle guarantees exact cancellation regardless of
    whether PX4 uses delta_angle (Auto, SENS_FLOW_GDLY < 0) or FC gyro (SENS_FLOW_GDLY >= 0 / Internal).
    """
    dt = max(1e-3, float(dt_s))
    range_m = max(0.15, float(hagl) / max(0.5, float(cos_tilt)))
    gx, gy, gz = float(gyro_frd[0]), float(gyro_frd[1]), float(gyro_frd[2])
    pf_x = -(float(vy_body) / range_m) * dt + gx * dt
    pf_y = +(float(vx_body) / range_m) * dt + gy * dt
    da = [gx * dt, gy * dt, gz * dt]
    q_u8 = int(max(0, min(255, round(float(quality)))))
    ts = max(0, int(stamp_us))
    return {
        "timestamp": ts,
        "timestamp_sample": ts,
        "device_id": int(device_id),
        "pixel_flow": [float(pf_x), float(pf_y)],
        "delta_angle": [float(da[0]), float(da[1]), float(da[2])],
        "delta_angle_available": True,
        "distance_m": float("nan"),
        "distance_available": False,
        "integration_timespan_us": int(round(dt * 1e6)),
        "quality": q_u8,
        "error_count": 0,
        "max_flow_rate": 7.4,
        "min_ground_distance": 0.02,
        "max_ground_distance": 12.0,
        "mode": 2,  # MODE_LOWLIGHT (matches GZBridge.cpp:379)
    }


# ---- Lidar rigid shift / jitter / clutter helpers (pure NumPy, testable without ROS) --------------

def shift_scan_ranges(ranges, angle_min, angle_inc, range_min, range_max, dx_body, dy_body):
    """Apply a coherent 2D rigid body-frame shift (dx_body, dy_body) to a 2D LaserScan.

    Shifts apparent wall points by (-dx_body, -dy_body) in lidar FLU frame so scan-to-map ICP
    recovers a pose shifted by (+dx_body, +dy_body). Re-bins onto the original angular grid keeping
    the nearest hit per ray (occlusion-correct) and interpolates isolated 1-bin gaps.
    """
    r_in = np.asarray(ranges, dtype=float)
    n = len(r_in)
    if n == 0 or (abs(dx_body) < 1e-9 and abs(dy_body) < 1e-9):
        return r_in.copy()

    ang = float(angle_min) + float(angle_inc) * np.arange(n, dtype=float)
    rmax_eff = float(range_max) if range_max > 0.0 else 12.0
    rmin_eff = max(0.01, float(range_min))
    valid = np.isfinite(r_in) & (r_in >= rmin_eff) & (r_in <= rmax_eff)
    if not np.any(valid):
        return r_in.copy()

    rv = r_in[valid]
    av = ang[valid]
    px = rv * np.cos(av) - float(dx_body)
    py = rv * np.sin(av) - float(dy_body)
    rn = np.hypot(px, py)
    an = np.arctan2(py, px)

    full_circle = abs(abs(n * float(angle_inc)) - 2.0 * math.pi) < 2.5 * abs(float(angle_inc))
    if full_circle:
        da = (an - float(angle_min)) % (2.0 * math.pi)
        idx = np.rint(da / float(angle_inc)).astype(int) % n
        keep = (rn >= rmin_eff) & (rn <= rmax_eff)
    else:
        idx = np.rint((an - float(angle_min)) / float(angle_inc)).astype(int)
        keep = (idx >= 0) & (idx < n) & (rn >= rmin_eff) & (rn <= rmax_eff)

    out = np.full(n, np.inf, dtype=float)
    for k, rk in zip(idx[keep], rn[keep]):
        if rk < out[k]:
            out[k] = rk

    # Fill isolated 1-bin shadows between adjacent coherent wall returns
    filled = out.copy()
    for k in range(n):
        if np.isfinite(out[k]):
            continue
        if full_circle:
            l_v, r_v = out[(k - 1) % n], out[(k + 1) % n]
        elif 0 < k < n - 1:
            l_v, r_v = out[k - 1], out[k + 1]
        else:
            continue
        if np.isfinite(l_v) and np.isfinite(r_v) and abs(l_v - r_v) < 0.5:
            filled[k] = 0.5 * (l_v + r_v)
    return filled


def sample_lidar_jitter(jitter_m, rng, max_radius_sig=2.5):
    """Sample isotropic 2D per-scan jitter (jx, jy) with radial clamp <= max_radius_sig * sigma."""
    sigma = float(jitter_m)
    if sigma <= 0.0:
        return 0.0, 0.0
    jx, jy = float(rng.normal(0.0, sigma)), float(rng.normal(0.0, sigma))
    lim = max(0.0, float(max_radius_sig)) * sigma
    r = math.hypot(jx, jy)
    if lim > 0.0 and r > lim:
        scale = lim / r
        jx *= scale
        jy *= scale
    return jx, jy


def apply_lidar_jitter(ranges, angle_min, angle_inc, range_min, range_max, jitter_m, rng,
                       beam_noise_frac=0.15):
    """Apply coherent per-scan 2D pose-equivalent jitter (~jitter_m) + small per-beam range noise."""
    r_in = np.asarray(ranges, dtype=float)
    sigma = float(jitter_m)
    if sigma <= 0.0 or len(r_in) == 0:
        return r_in.copy(), (0.0, 0.0)
    jx, jy = sample_lidar_jitter(sigma, rng)
    out = shift_scan_ranges(r_in, angle_min, angle_inc, range_min, range_max, jx, jy)
    if beam_noise_frac > 0.0:
        rmax_eff = float(range_max) if range_max > 0.0 else 12.0
        rmin_eff = max(0.01, float(range_min))
        fin = np.isfinite(out) & (out >= rmin_eff) & (out <= rmax_eff)
        if np.any(fin):
            out[fin] = np.clip(out[fin] + rng.normal(0.0, sigma * float(beam_noise_frac), int(fin.sum())),
                               rmin_eff, rmax_eff)
    return out, (jx, jy)


def apply_lidar_clutter(ranges, range_min, range_max, frac, rng):
    """Replace `frac` of valid scan beams with dynamic unmapped clutter returns (>= 0.55 m off walls)."""
    out = np.asarray(ranges, dtype=float).copy()
    n = len(out)
    frac = max(0.0, min(0.95, float(frac)))
    if n == 0 or frac <= 0.0:
        return out
    rmin_eff = max(0.35, float(range_min) + 0.15)
    rmax_eff = min(float(range_max) - 0.15, 7.8) if range_max > 0.0 else 7.8
    valid_idx = np.nonzero(np.isfinite(out) & (out >= float(range_min)) & (out <= (float(range_max) if range_max > 0 else 12.0)))[0]
    if len(valid_idx) == 0:
        return out

    target_k = max(1, int(round(frac * len(valid_idx))))
    chosen = set()
    # Generate realistic 1-4 beam clutter clusters (bystanders/tripods/boxes) until target_k beams replaced
    attempts = 0
    max_attempts = max(100, target_k * 8)
    while len(chosen) < target_k and attempts < max_attempts:
        attempts += 1
        seed_pos = int(rng.integers(0, len(valid_idx)))
        arc_len = min(int(rng.integers(1, 5)), target_k - len(chosen))
        base_r = float(out[valid_idx[seed_pos]])
        # Pick clutter distance strictly >= 0.55 m away from wall so ICP marks it non-inlier
        if base_r > rmin_eff + 0.70:
            c_r = float(rng.uniform(rmin_eff, base_r - 0.55))
        elif base_r + 0.65 < rmax_eff:
            c_r = float(rng.uniform(base_r + 0.65, rmax_eff))
        else:
            c_r = rmin_eff
        for offset in range(arc_len):
            vi = int(valid_idx[(seed_pos + offset) % len(valid_idx)])
            if vi not in chosen:
                chosen.add(vi)
                r_orig = float(out[vi])
                # Ensure every beam in the arc stays >= 0.50 m away from its wall
                r_cand = c_r + float(rng.normal(0.0, 0.03))
                if abs(r_cand - r_orig) < 0.50:
                    if r_orig > rmin_eff + 0.65:
                        r_cand = float(rng.uniform(rmin_eff, r_orig - 0.55))
                    elif r_orig + 0.60 < rmax_eff:
                        r_cand = float(rng.uniform(r_orig + 0.60, rmax_eff))
                out[vi] = float(max(rmin_eff, min(rmax_eff, r_cand)))
                if len(chosen) >= target_k:
                    break
    return out


def apply_bystander_walk(ranges, angle_min, angle_inc, range_min, range_max, rt, bystander_specs, rng=None):
    """Inject moving-bystander arc returns linearly sweeping r0 -> r1 over [A, B] s.

    Models a person walking away behind the drone (e.g. log27 t=31-35 s: Bw 2.06 -> 8.01 m at
    180 +- 20 deg): physically occludes any farther wall/inf return inside the angular sector with
    slight torso curvature (+0.08 m toward arc edges) and optional +-2 cm surface jitter.
    """
    out = np.asarray(ranges, dtype=float).copy()
    n = len(out)
    if n == 0 or not bystander_specs or rt < 0.0:
        return out, False
    ang = float(angle_min) + float(angle_inc) * np.arange(n, dtype=float)
    rmin_eff = max(0.05, float(range_min))
    rmax_eff = float(range_max) if range_max > 0.0 else 12.0
    any_active = False
    for a_b, b_b, r0, r1, center_rad, half_rad in bystander_specs:
        if not (a_b <= rt <= b_b) or half_rad <= 0.0:
            continue
        any_active = True
        u = max(0.0, min(1.0, (float(rt) - a_b) / max(b_b - a_b, 1e-6)))
        r_byst = r0 + u * (r1 - r0)
        da = np.abs((ang - center_rad + math.pi) % (2.0 * math.pi) - math.pi)
        in_arc = da <= half_rad
        if not np.any(in_arc):
            continue
        idx = np.nonzero(in_arc)[0]
        frac_edge = da[idx] / max(half_rad, 1e-6)
        r_arc = r_byst + 0.08 * (frac_edge * frac_edge)
        if rng is not None:
            r_arc = r_arc + rng.normal(0.0, 0.02, len(idx))
        in_rng = (r_arc >= rmin_eff) & (r_arc <= rmax_eff)
        for k, rk in zip(idx[in_rng], r_arc[in_rng]):
            orig = out[k]
            if (not np.isfinite(orig)) or (rk < orig):
                out[k] = float(rk)
    return out, any_active


# ---- Monotonic FIFO VIO delay + jitter buffer (Mode 6) --------------------------------------------

class DelayQueue(object):
    """FIFO monotonic delay queue with uniform +-jitter_ms preserving original message timestamps."""

    def __init__(self, delay_ms=0.0, jitter_ms=0.0, rng=None):
        self.delay_s = max(0.0, float(delay_ms) * 1e-3)
        self.jitter_s = max(0.0, float(jitter_ms) * 1e-3)
        self.rng = rng if rng is not None else np.random.default_rng(12345)
        self._q = collections.deque()  # (due_t, item)
        self._last_due = -1e18

    @property
    def active(self):
        return self.delay_s > 0.0 or self.jitter_s > 0.0

    def push(self, enqueue_t, item):
        enqueue_t = float(enqueue_t)
        if not self.active:
            self._q.append((enqueue_t, item))
            return enqueue_t
        jit = float(self.rng.uniform(-self.jitter_s, self.jitter_s)) if self.jitter_s > 0.0 else 0.0
        d = max(0.0, self.delay_s + jit)
        due_t = max(enqueue_t + d, self._last_due)
        self._last_due = due_t
        self._q.append((due_t, item))
        return due_t

    def pop_due(self, now_t):
        now_t = float(now_t)
        ready = []
        while self._q and self._q[0][0] <= now_t + 1e-6:
            ready.append(self._q.popleft()[1])
        return ready

    def clear(self):
        self._q.clear()
        self._last_due = -1e18

    def __len__(self):
        return len(self._q)


def _quat_xyzw_to_rot(qx, qy, qz, qw):
    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ], dtype=float)


def _yaw_from_quat_xyzw(qx, qy, qz, qw):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _make_scan(m, r):
    out = LaserScan()
    out.header = m.header
    out.angle_min = m.angle_min
    out.angle_max = m.angle_max
    out.angle_increment = m.angle_increment
    out.time_increment = m.time_increment
    out.scan_time = m.scan_time
    out.range_min = m.range_min
    out.range_max = m.range_max
    out.ranges = [float(v) for v in r]
    out.intensities = []
    return out


def corridor_scan(m, half_width=2.0, world_pose=None, wall_yaw=0.0, mount=(0.0, 0.0, 0.23)):
    """Replace scan ranges with two parallel walls at +-half_width (body-fixed or 3D world-fixed)."""
    n = len(m.ranges)
    ang = m.angle_min + m.angle_increment * np.arange(n)
    if world_pose is None:
        s = np.abs(np.sin(ang))
        r = np.where(s > 0.25, half_width / np.maximum(s, 1e-6), np.inf)
        r = np.where((r >= m.range_min) & (r <= min(m.range_max, 7.5)), r, np.inf)
        return _make_scan(m, r)
    if len(world_pose) == 3:
        px, py, yaw = world_pose
        y_perp = -math.sin(wall_yaw) * px + math.cos(wall_yaw) * py
        d_perp = np.sin(yaw + ang - wall_yaw)
    else:
        px, py, qx, qy, qz, qw = world_pose
        R_wb = _quat_xyzw_to_rot(qx, qy, qz, qw)
        m_off = R_wb @ np.asarray(mount, float)
        sx, sy = px + float(m_off[0]), py + float(m_off[1])
        rays_b = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1)
        rays_w = rays_b @ R_wb.T
        cw, sw = math.cos(wall_yaw), math.sin(wall_yaw)
        y_perp = -sw * sx + cw * sy
        d_perp = -sw * rays_w[:, 0] + cw * rays_w[:, 1]
    r = np.full(n, np.inf, float)
    pos = d_perp > 1e-4
    neg = d_perp < -1e-4
    if y_perp < half_width:
        r[pos] = (half_width - y_perp) / d_perp[pos]
    if y_perp > -half_width:
        r[neg] = (-half_width - y_perp) / d_perp[neg]
    rmax = min(float(m.range_max), 12.0) if m.range_max > 0.0 else 12.0
    r = np.where((r >= m.range_min) & (r <= rmax), r, np.inf)
    return _make_scan(m, r)


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--drift", default="", help='"scale yaw_deg_min rw_m_sqrts", e.g. "0.03 2.0 0.06"')
    ap.add_argument("--vio-jumps", default="", help='comma list "T:dist[:ang_deg]" after take-off')
    ap.add_argument("--vio-yaw-jumps", default="", help='comma list "T:deg" after take-off')
    ap.add_argument("--vio-yaw-ramps", default="", help='comma list "A-B:deg_s" after take-off')
    ap.add_argument("--vio-drop", default="", help='comma list "A-B" s after take-off: drop VIO poses')
    ap.add_argument("--vio-freeze", default="", help='comma list "A-B" s after take-off: freeze VIO pose')
    ap.add_argument("--drop-points", action="store_true", help="also drop points_{msckf,slam} during --vio-drop")
    ap.add_argument("--points-drop", default="", help='comma list "A-B" s after take-off: drop pointclouds')
    ap.add_argument("--vio-delay-ms", type=float, default=0.0,
                    help="ms, buffered FIFO delay on /fault/poseimu and /fault/points_* (e.g. 160 for Nano lag)")
    ap.add_argument("--vio-delay-jitter-ms", type=float, default=0.0,
                    help="ms, +-uniform jitter added to --vio-delay-ms (e.g. 30)")
    ap.add_argument("--lidar-drop", default="", help='comma list "A-B" s after take-off: drop /scan')
    ap.add_argument("--lidar-jitter-m", type=float, default=0.0,
                    help="m, per-axis std of coherent 2D scan jitter (e.g. 0.015 -> ~5-6 cm p95 hover step matching log26)")
    ap.add_argument("--lidar-offset-relock", default="",
                    help='comma list "T:dx:dy[:drop_s]" map-ENU offset relock (default drop_s=2.5)')
    ap.add_argument("--lidar-clutter", default="",
                    help='comma list "A-B:frac" dynamic unmapped clutter fraction on /fault/scan (e.g. 0.28)')
    ap.add_argument("--bystander-walk", default="",
                    help='comma list "A-B:r0:r1:deg_center:deg_half" moving bystander arc on /fault/scan (e.g. "31-35:2.06:8.01:180:20")')
    ap.add_argument("--corridor", default="", help='comma list "A-B" s after take-off: parallel-wall scan')
    ap.add_argument("--corridor-mode", choices=("body", "world-room"), default="body")
    ap.add_argument("--corridor-width", type=float, default=None, help="half-width m (default 2.0 body, 6.9 world-room)")
    ap.add_argument("--corridor-yaw", type=float, default=0.0, help="deg, world-room corridor wall yaw")
    ap.add_argument("--corridor-narrow", default="", help='comma list "A-B[:W[:YAW]]" world-fixed narrow walls')
    ap.add_argument("--of-alias", default="",
                    help='comma list "A-B:vx:vy:q[:ramp_s]" body-FRD optical-flow aliasing via /fmu/in/sensor_optical_flow')
    ap.add_argument("--of-alias-mode", choices=("override", "add"), default="override",
                    help="override sets aliased body vel to (vx,vy); add adds (vx,vy) to true body vel")
    ap.add_argument("--of-rate", type=float, default=50.0, help="Hz, optical-flow injection rate (default 50)")
    ap.add_argument("--of-ramp-s", type=float, default=1.0,
                    help="s, onset ramp from true vel to aliased vel so EKF2 3-sigma gate is dragged smoothly (0 = step)")
    ap.add_argument("--of-pass-truth", action="store_true",
                    help="also publish truthful synthetic flow outside --of-alias windows (for SIM_GZ_EN_FLOW=0)")
    return ap


def main():
    a = build_arg_parser().parse_args()
    if not _HAS_ROS:
        raise RuntimeError("ev_fault_inject.py requires ROS 2 (source scripts/env.sh)")

    drift_s = drift_y = drift_rw = 0.0
    if a.drift:
        toks = a.drift.split()
        drift_s, drift_y, drift_rw = float(toks[0]), float(toks[1]), float(toks[2])
    jumps = parse_jumps(a.vio_jumps)
    yaw_jumps = parse_yaw_jumps(a.vio_yaw_jumps)
    yaw_ramps = parse_yaw_ramps(a.vio_yaw_ramps)
    vio_drops = parse_windows(a.vio_drop)
    vio_freezes = parse_windows(a.vio_freeze)
    points_drops = parse_windows(a.points_drop)
    lidar_drops = parse_windows(a.lidar_drop)
    lidar_relocks = parse_lidar_offset_relocks(a.lidar_offset_relock)
    lidar_clutters = parse_lidar_clutter(a.lidar_clutter)
    bystander_walks = parse_bystander_walks(a.bystander_walk)
    corridors = parse_windows(a.corridor)
    narrow_corridors = parse_narrow_corridors(a.corridor_narrow)
    of_aliases = parse_of_alias(a.of_alias)
    corr_width = a.corridor_width if a.corridor_width is not None else (6.9 if a.corridor_mode == "world-room" else 2.0)
    corr_yaw = math.radians(a.corridor_yaw)

    rclpy.init()
    node = rclpy.create_node("ev_fault_inject", parameter_overrides=[Parameter("use_sim_time", value=True)])
    pub_pose = node.create_publisher(PoseWithCovarianceStamped, "/fault/poseimu", 20)
    pub_msckf = node.create_publisher(PointCloud2, "/fault/points_msckf", 10)
    pub_slam = node.create_publisher(PointCloud2, "/fault/points_slam", 10)
    pub_scan = node.create_publisher(LaserScan, "/fault/scan", qos_profile_sensor_data)

    pub_of = None
    need_of = bool(of_aliases) or bool(a.of_pass_truth)
    if need_of:
        if not _HAS_PX4_MSGS:
            raise RuntimeError("--of-alias / --of-pass-truth requires px4_msgs (source scripts/env.sh / PX4_MSGS_OVERLAY)")
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        of_ver = int(getattr(SensorOpticalFlow, "MESSAGE_VERSION", 0) or 0)
        of_topic = "/fmu/in/sensor_optical_flow" + (("_v%d" % of_ver) if of_ver > 0 else "")
        pub_of = node.create_publisher(SensorOpticalFlow, of_topic, px4_qos)

    rng = np.random.default_rng(a.seed * 7919 + 13)
    rng_scan = np.random.default_rng(a.seed * 104723 + 31)
    q_pose = DelayQueue(a.vio_delay_ms, a.vio_delay_jitter_ms, rng=np.random.default_rng(a.seed * 3571 + 7))
    q_msckf = DelayQueue(a.vio_delay_ms, a.vio_delay_jitter_ms, rng=np.random.default_rng(a.seed * 3571 + 11))
    q_slam = DelayQueue(a.vio_delay_ms, a.vio_delay_jitter_ms, rng=np.random.default_rng(a.seed * 3571 + 19))

    st = {
        "z0": None,
        "t_air": None,
        "t0_drift": None,
        "prev_vio": None,
        "out_xy": None,
        "last_pose_out": None,
        "jump_idx": 0,
        "jump_off": [0.0, 0.0],
        "yjump_idx": 0,
        "yjump_off": 0.0,
        "truth_pose": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        "truth_z": 0.0,
        "truth_prev": None,  # (t, x, y, z, R)
        "truth_v_frd": (0.0, 0.0, 0.0),
        "truth_w_frd": (0.0, 0.0, 0.0),
        "truth_cos_tilt": 1.0,
        "fc_hagl": None,
        "px4_off_us": 0.0,
        "px4_off_max": -1e18,
        "px4_off_n": 0,
        "logged": set(),
    }

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def rel_t():
        if st["t_air"] is None:
            return -1.0
        return now_s() - st["t_air"]

    def flush_queues():
        n = now_s()
        for msg in q_pose.pop_due(n):
            pub_pose.publish(msg)
        for msg in q_msckf.pop_due(n):
            pub_msckf.publish(msg)
        for msg in q_slam.pop_due(n):
            pub_slam.publish(msg)

    def on_truth(m):
        p = m.pose.pose.position
        o = m.pose.pose.orientation
        x, y, z = float(p.x), float(p.y), float(p.z)
        qx, qy, qz, qw = float(o.x), float(o.y), float(o.z), float(o.w)
        st["truth_pose"] = (x, y, qx, qy, qz, qw)
        st["truth_z"] = z
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if t <= 0.0:
            t = now_s()
        R = _quat_xyzw_to_rot(qx, qy, qz, qw)
        st["truth_cos_tilt"] = max(0.2, float(R[2, 2]))
        if st["truth_prev"] is not None:
            tp, xp, yp, zp, Rp = st["truth_prev"]
            dt = t - tp
            if 1e-4 < dt < 0.5:
                v_enu = np.array([(x - xp) / dt, (y - yp) / dt, (z - zp) / dt], dtype=float)
                v_flu = R.T @ v_enu
                st["truth_v_frd"] = (float(v_flu[0]), float(-v_flu[1]), float(-v_flu[2]))
                dR = Rp.T @ R
                w_flu = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=float) / (2.0 * dt)
                st["truth_w_frd"] = (float(w_flu[0]), float(-w_flu[1]), float(-w_flu[2]))
        st["truth_prev"] = (t, x, y, z, R)

        if st["z0"] is None:
            st["z0"] = z
        elif st["t_air"] is None and z > st["z0"] + 0.5:
            st["t_air"] = now_s()
            print("ev_fault_inject: airborne at t=%.2f s" % st["t_air"], flush=True)

    if need_of and VehicleLocalPosition is not None:
        px4_qos_sub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        def on_lpos(m):
            n = now_s()
            if n > 0.0 and st["px4_off_n"] < 100:
                st["px4_off_max"] = max(st["px4_off_max"], float(m.timestamp) - n * 1e6)
                st["px4_off_n"] += 1
                st["px4_off_us"] = st["px4_off_max"]
            if bool(m.dist_bottom_valid) and math.isfinite(float(m.dist_bottom)) and float(m.dist_bottom) > 0.02:
                st["fc_hagl"] = float(m.dist_bottom)

        lpos_topics = ["/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"]
        vlp_ver = int(getattr(VehicleLocalPosition, "MESSAGE_VERSION", 0) or 0)
        if vlp_ver > 0:
            vname = "/fmu/out/vehicle_local_position_v%d" % vlp_ver
            if vname not in lpos_topics:
                lpos_topics.append(vname)
        for nm in lpos_topics:
            node.create_subscription(VehicleLocalPosition, nm, on_lpos, px4_qos_sub)

    def on_of_timer():
        if pub_of is None:
            return
        rt = rel_t()
        n = now_s()
        if n <= 0.0:
            return
        alias = compute_of_alias_vel(rt, of_aliases, st["truth_v_frd"][:2],
                                     mode=a.of_alias_mode, default_ramp_s=a.of_ramp_s)
        if alias is not None:
            vx_b, vy_b, q = alias
            if "of_alias" not in st["logged"]:
                st["logged"].add("of_alias")
                print("ev_fault_inject: OF alias active (vx=%.2f vy=%.2f q=%d) at rel=%.1f s" % (
                    vx_b, vy_b, q, rt), flush=True)
        elif a.of_pass_truth:
            vx_b, vy_b, q = st["truth_v_frd"][0], st["truth_v_frd"][1], 220
        else:
            return
        hagl = st["fc_hagl"] if st["fc_hagl"] is not None else max(0.15, st["truth_z"] - 0.12)
        stamp_us = max(0, int(n * 1e6 + st["px4_off_us"]))
        d = build_of_sample(vx_b, vy_b, hagl, 1.0 / max(1.0, a.of_rate), q,
                            gyro_frd=st["truth_w_frd"], cos_tilt=st["truth_cos_tilt"], stamp_us=stamp_us)
        msg = SensorOpticalFlow()
        msg.timestamp = d["timestamp"]
        msg.timestamp_sample = d["timestamp_sample"]
        msg.device_id = d["device_id"]
        msg.pixel_flow = d["pixel_flow"]
        msg.delta_angle = d["delta_angle"]
        msg.delta_angle_available = d["delta_angle_available"]
        msg.distance_m = d["distance_m"]
        msg.distance_available = d["distance_available"]
        msg.integration_timespan_us = d["integration_timespan_us"]
        msg.quality = d["quality"]
        msg.error_count = d["error_count"]
        msg.max_flow_rate = d["max_flow_rate"]
        msg.min_ground_distance = d["min_ground_distance"]
        msg.max_ground_distance = d["max_ground_distance"]
        msg.mode = d["mode"]
        pub_of.publish(msg)

    def points_blocked(rt):
        if rt < 0.0:
            return False
        return in_any(rt, points_drops) or (a.drop_points and in_any(rt, vio_drops))

    def on_msckf(m):
        rt = rel_t()
        if points_blocked(rt):
            if "pdrop" not in st["logged"]:
                st["logged"].add("pdrop")
                print("ev_fault_inject: points drop active at rel=%.1f s" % rt, flush=True)
            return
        if q_msckf.active:
            q_msckf.push(now_s(), m)
            flush_queues()
        else:
            pub_msckf.publish(m)

    def on_slam(m):
        rt = rel_t()
        if points_blocked(rt):
            return
        if q_slam.active:
            q_slam.push(now_s(), m)
            flush_queues()
        else:
            pub_slam.publish(m)

    def on_pose(m):
        rt = rel_t()
        if rt >= 0.0 and in_any(rt, vio_drops):
            if "vdrop" not in st["logged"]:
                st["logged"].add("vdrop")
                print("ev_fault_inject: VIO drop active at rel=%.1f s" % rt, flush=True)
            return
        while st["jump_idx"] < len(jumps) and rt >= jumps[st["jump_idx"]][0]:
            tj, jx, jy, mag = jumps[st["jump_idx"]]
            st["jump_off"][0] += jx
            st["jump_off"][1] += jy
            st["jump_idx"] += 1
            print("ev_fault_inject: VIO jump %.2f m at rel=%.1f s" % (mag, rt), flush=True)
        while st["yjump_idx"] < len(yaw_jumps) and rt >= yaw_jumps[st["yjump_idx"]][0]:
            _tj, dyaw, deg = yaw_jumps[st["yjump_idx"]]
            st["yjump_off"] += dyaw
            st["yjump_idx"] += 1
            print("ev_fault_inject: VIO yaw jump %+.1f deg at rel=%.1f s" % (deg, rt), flush=True)

        p, o = m.pose.pose.position, m.pose.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        ox, oy = float(p.x), float(p.y)
        qx, qy, qz, qw = float(o.x), float(o.y), float(o.z), float(o.w)

        th_ramp = 0.0
        if rt >= 0.0 and yaw_ramps:
            for a_w, b_w, rate in yaw_ramps:
                if rt >= a_w:
                    th_ramp += rate * max(0.0, min(rt, b_w) - a_w)
                    if "yramp_%.1f" % a_w not in st["logged"]:
                        st["logged"].add("yramp_%.1f" % a_w)
                        print("ev_fault_inject: VIO yaw ramp %.2f deg/s at rel=%.1f s" % (math.degrees(rate), rt), flush=True)

        has_xy_drift = (drift_s != 0.0 or drift_y != 0.0 or drift_rw != 0.0)
        has_yaw_fault = (st["yjump_off"] != 0.0 or th_ramp != 0.0)
        if has_xy_drift or has_yaw_fault or st["out_xy"] is not None:
            if st["t0_drift"] is None or (st["prev_vio"] is not None and (t <= st["prev_vio"][0] or t - st["prev_vio"][0] > 1.0)):
                st["t0_drift"] = t
                st["prev_vio"] = (t, ox, oy)
                st["out_xy"] = (ox, oy)
            th = (math.radians(drift_y) / 60.0 * (t - st["t0_drift"]) if drift_y != 0.0 else 0.0) + th_ramp + st["yjump_off"]
            dt = t - st["prev_vio"][0]
            dx = (ox - st["prev_vio"][1]) * (1.0 + drift_s)
            dy = (oy - st["prev_vio"][2]) * (1.0 + drift_s)
            c, s = math.cos(th), math.sin(th)
            nx, ny = rng.normal(0.0, drift_rw * math.sqrt(max(dt, 0.0)), 2) if (dt > 0.0 and drift_rw != 0.0) else (0.0, 0.0)
            ox = st["out_xy"][0] + c * dx - s * dy + nx
            oy = st["out_xy"][1] + s * dx + c * dy + ny
            st["prev_vio"] = (t, float(p.x), float(p.y))
            st["out_xy"] = (ox, oy)
            hs, hc = math.sin(th * 0.5), math.cos(th * 0.5)
            qx, qy, qz, qw = (hc * qx - hs * qy, hc * qy + hs * qx, hc * qz + hs * qw, hc * qw - hs * qz)

        px_out = ox + st["jump_off"][0]
        py_out = oy + st["jump_off"][1]
        pz_out = float(p.z)

        if rt >= 0.0 and in_any(rt, vio_freezes) and st["last_pose_out"] is not None:
            if "vfreeze" not in st["logged"]:
                st["logged"].add("vfreeze")
                print("ev_fault_inject: VIO freeze active at rel=%.1f s" % rt, flush=True)
            px_out, py_out, pz_out, qx, qy, qz, qw = st["last_pose_out"]
        else:
            st["last_pose_out"] = (px_out, py_out, pz_out, qx, qy, qz, qw)

        out = PoseWithCovarianceStamped()
        out.header = m.header
        out.pose.covariance = m.pose.covariance
        out.pose.pose.position.x = px_out
        out.pose.pose.position.y = py_out
        out.pose.pose.position.z = pz_out
        out.pose.pose.orientation.x = qx
        out.pose.pose.orientation.y = qy
        out.pose.pose.orientation.z = qz
        out.pose.pose.orientation.w = qw
        if q_pose.active:
            q_pose.push(now_s(), out)
            flush_queues()
        else:
            pub_pose.publish(out)

    def on_scan(m):
        rt = rel_t()
        if rt >= 0.0 and in_any(rt, lidar_drops):
            return
        # Check offset-relock drop window and accumulate map-frame offset after drop_s
        relock_dx_map = 0.0
        relock_dy_map = 0.0
        if rt >= 0.0 and lidar_relocks:
            for idx_r, (t_r, dx_r, dy_r, drop_s) in enumerate(lidar_relocks):
                if t_r <= rt < t_r + drop_s:
                    key = "lrelock_drop_%d" % idx_r
                    if key not in st["logged"]:
                        st["logged"].add(key)
                        print("ev_fault_inject: lidar offset-relock drop (%.1fs) at rel=%.1f s" % (drop_s, rt), flush=True)
                    return
                if rt >= t_r + drop_s:
                    relock_dx_map += dx_r
                    relock_dy_map += dy_r
                    key = "lrelock_off_%d" % idx_r
                    if key not in st["logged"]:
                        st["logged"].add(key)
                        print("ev_fault_inject: lidar offset-relock shift (%+.2f,%+.2f)m active at rel=%.1f s" % (
                            dx_r, dy_r, rt), flush=True)

        scan_msg = m
        modified = False
        if rt >= 0.0:
            corridor_done = False
            for a_w, b_w, w_m, w_yaw in narrow_corridors:
                if a_w <= rt <= b_w:
                    key = "ncorr_%.1f" % a_w
                    if key not in st["logged"]:
                        st["logged"].add(key)
                        print("ev_fault_inject: narrow world corridor (w=%.1fm, yaw=%.0fdeg) at rel=%.1f s" % (
                            w_m, math.degrees(w_yaw), rt), flush=True)
                    scan_msg = corridor_scan(m, half_width=w_m, world_pose=st["truth_pose"], wall_yaw=w_yaw)
                    corridor_done = True
                    modified = True
                    break
            if not corridor_done and in_any(rt, corridors):
                if "corr" not in st["logged"]:
                    st["logged"].add("corr")
                    print("ev_fault_inject: %s corridor (w=%.1fm) at rel=%.1f s" % (
                        a.corridor_mode, corr_width, rt), flush=True)
                wp = st["truth_pose"] if a.corridor_mode == "world-room" else None
                scan_msg = corridor_scan(m, half_width=corr_width, world_pose=wp, wall_yaw=corr_yaw)
                modified = True

            # Active clutter fraction (if any)
            clutter_frac = 0.0
            for a_c, b_c, frac_c in lidar_clutters:
                if a_c <= rt <= b_c:
                    clutter_frac = max(clutter_frac, frac_c)
                    key = "clut_%.1f" % a_c
                    if key not in st["logged"]:
                        st["logged"].add(key)
                        print("ev_fault_inject: lidar clutter frac=%.2f at rel=%.1f s" % (frac_c, rt), flush=True)

            need_shift = (abs(relock_dx_map) > 1e-6 or abs(relock_dy_map) > 1e-6)
            need_jitter = (a.lidar_jitter_m > 0.0)
            has_bystander = any(a_b <= rt <= b_b for (a_b, b_b, *_rest) in bystander_walks)
            if need_shift or need_jitter or clutter_frac > 0.0 or has_bystander:
                ranges = np.asarray(scan_msg.ranges, dtype=float)
                tot_dx_b = 0.0
                tot_dy_b = 0.0
                if need_shift:
                    _, _, qx, qy, qz, qw = st["truth_pose"]
                    yaw_enu = _yaw_from_quat_xyzw(qx, qy, qz, qw)
                    cy, sy = math.cos(yaw_enu), math.sin(yaw_enu)
                    tot_dx_b += cy * relock_dx_map + sy * relock_dy_map
                    tot_dy_b += -sy * relock_dx_map + cy * relock_dy_map
                if need_jitter:
                    if "ljitter" not in st["logged"]:
                        st["logged"].add("ljitter")
                        print("ev_fault_inject: lidar jitter %.3f m active at rel=%.1f s" % (a.lidar_jitter_m, rt), flush=True)
                    jx, jy = sample_lidar_jitter(a.lidar_jitter_m, rng_scan)
                    tot_dx_b += jx
                    tot_dy_b += jy
                if need_shift or need_jitter:
                    ranges = shift_scan_ranges(ranges, scan_msg.angle_min, scan_msg.angle_increment,
                                               scan_msg.range_min, scan_msg.range_max, tot_dx_b, tot_dy_b)
                    if need_jitter:
                        rmax_eff = float(scan_msg.range_max) if scan_msg.range_max > 0.0 else 12.0
                        rmin_eff = max(0.01, float(scan_msg.range_min))
                        fin = np.isfinite(ranges) & (ranges >= rmin_eff) & (ranges <= rmax_eff)
                        if np.any(fin):
                            ranges[fin] = np.clip(
                                ranges[fin] + rng_scan.normal(0.0, a.lidar_jitter_m * 0.15, int(fin.sum())),
                                rmin_eff, rmax_eff,
                            )
                if clutter_frac > 0.0:
                    ranges = apply_lidar_clutter(ranges, scan_msg.range_min, scan_msg.range_max, clutter_frac, rng_scan)
                if has_bystander:
                    if "byst" not in st["logged"]:
                        st["logged"].add("byst")
                        print("ev_fault_inject: bystander walk active at rel=%.1f s" % rt, flush=True)
                    ranges, _ = apply_bystander_walk(
                        ranges, scan_msg.angle_min, scan_msg.angle_increment,
                        scan_msg.range_min, scan_msg.range_max, rt, bystander_walks, rng=rng_scan,
                    )
                scan_msg = _make_scan(scan_msg, ranges)
                modified = True

        pub_scan.publish(scan_msg if modified else m)

    node.create_subscription(Odometry, "/sim/ground_truth/odom", on_truth, 20)
    node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 50)
    node.create_subscription(PointCloud2, "/ov_msckf/points_msckf", on_msckf, 10)
    node.create_subscription(PointCloud2, "/ov_msckf/points_slam", on_slam, 10)
    node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)

    if q_pose.active:
        node.create_timer(0.01, flush_queues)
    if pub_of is not None:
        node.create_timer(1.0 / max(1.0, a.of_rate), on_of_timer)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
