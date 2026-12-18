#!/usr/bin/env python3
"""Wave 4 Phase A R&D: SOTA ESDF-Free B-Spline Planning, Closed-Form CBF-QP & ORCA Avoidance.

Read-only offline research & A/B benchmark suite (touches ZERO production files, ZERO hardware).
All core algorithmic modules (`solve_2d_halfplane_qp`, `CbfQpSafetyFilter`, `EgoBsplineOptimizer`,
`OrcaDynamicFilter`, `LidarBystanderTracker`, `EgoBsplineMissionNav`) are strictly Python 3.6.9 +
NumPy compatible for Wave 4 Phase B promotion onto the Jetson Nano.

SOTA Algorithms Implemented & Cited:
  1. Exact 2D Half-Plane Minimum-Intervention QP (`solve_2d_halfplane_qp`):
       van den Berg et al., "Reciprocal n-Body Collision Avoidance", ISRR 2009 / STAR 2011
       (`https://github.com/snape/RVO2`, linearProgram1 / linearProgram2 / linearProgram3).
       Solves min_{||v|| <= vmax} 0.5 ||v - v_nom||^2 s.t. n_i . v >= c_i globally in < 0.03 ms,
       with exact minimax-violation fallback when overcrowded.
  2. Minimum-Intervention Braking-Aware 2D CBF-QP Safety Filter (`CbfQpSafetyFilter`):
       Ames et al., "Control Barrier Functions: Theory and Applications", ECC 2019 (arXiv:1903.11199);
       Singletary et al., "Comparative Analysis of CBFs and APFs", IROS 2021 (arXiv:2010.09819);
       Singletary et al., "Onboard Safety Guarantees for Racing Drones", IEEE RA-L 2022 (arXiv:2201.04331).
       Preserves 100% tangential velocity while enforcing stopping-distance barriers under PX4 lag.
  3. EGO-Planner ESDF-Free {p, v} Cubic B-Spline Local Planner + Curvature Profiler + FASTER
     Depth-Visibility-Gated Yaw-While-Moving (`EgoBsplineOptimizer`, `EgoBsplineMissionNav`):
       Zhou et al., "EGO-Planner: An ESDF-Free Gradient-Based Local Planner for Quadrotors",
       IEEE RA-L 2021 (arXiv:2008.08835, `https://github.com/ZJU-FAST-Lab/ego-planner`);
       Zhou et al., EGO-Planner-v2, Science Robotics 2022 (`https://github.com/ZJU-FAST-Lab/EGO-Planner-v2`);
       Tordesillas et al., "FASTER: Fast and Safe Trajectory Planner for Navigation in Unknown
       Environments", IEEE T-RO 2021 (arXiv:2001.04420, `https://github.com/mit-acl/faster`).
  4. ORCA Non-Cooperative Dynamic-Bystander Avoidance + 10 Hz Lidar Moving-Cluster Tracker
     (`OrcaDynamicFilter`, `LidarBystanderTracker`):
       Fiorini & Shiller, IJRR 1998; van den Berg et al., STAR 2011 (`snape/RVO2`), configured with
       non-cooperative responsibility w = 1.0 for walking humans (1.2 m/s) and unified into the
       exact same 2D half-plane QP as static CBF constraints.

Usage:
  OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning \\
      real/laptop/rd_sota_planning_cbf.py --json-out /dev/shm/tmp/rd_sota_planning.json
"""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (ROOT / "real/jetson", ROOT / "real/loopclose", ROOT / "scripts", ROOT):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

import mission_nav as mn  # noqa: E402
import mission_test as mt  # noqa: E402
import offboard_exec as oe  # noqa: E402
import rl_policy_np as rp  # noqa: E402
import rl_px4_sitl_bench as rlb  # noqa: E402
from obstacle_px4 import lidar_bins as obs_lidar_bins, merge as obs_merge  # noqa: E402
from pad import Detector, rotation  # noqa: E402
from rth_pad import rays as pad_rays, render as pad_render  # noqa: E402

OBS_NB = 72
OBS_UNKNOWN = 65535
NANO_CPU_SCALE = 7.0  # empirically measured laptop->Jetson Nano A57 scale factor (#180/#182)
_EPS = 1e-9


# ======================================================================
# Module 1: Exact 2D Half-Plane QP / LP Solver (snape/RVO2 LP1/LP2/LP3)
# ======================================================================

def _det2(ax, ay, bx, by):
    return ax * by - ay * bx


def make_halfplane(nx, ny, c):
    """Convert normalized half-plane constraint n . v >= c into RVO2 line (px, py, dx, dy).

    Feasible half-plane is to the LEFT of directed line p + t * d:
      det(d, v - p) = dx * (vy - py) - dy * (vx - px) = nx * vx + ny * vy - c >= 0
    with d = (ny, -nx), p = (c * nx, c * ny).
    """
    nrm = math.hypot(nx, ny)
    if nrm < _EPS or not math.isfinite(nrm) or not math.isfinite(c):
        return None
    inv = 1.0 / nrm
    ux = nx * inv
    uy = ny * inv
    c_n = c * inv
    return (c_n * ux, c_n * uy, uy, -ux)


def _linear_program_1(lines, line_no, radius, opt_x, opt_y, direction_opt):
    px, py, dx, dy = lines[line_no]
    dot_p = px * dx + py * dy
    disc = dot_p * dot_p + radius * radius - (px * px + py * py)
    if disc < 0.0:
        return False, 0.0, 0.0
    sqrt_disc = math.sqrt(disc)
    t_left = -dot_p - sqrt_disc
    t_right = -dot_p + sqrt_disc

    for i in range(line_no):
        ipx, ipy, idx, idy = lines[i]
        denom = dx * idy - dy * idx  # det(d_line, d_i)
        num = idx * (py - ipy) - idy * (px - ipx)  # det(d_i, p_line - p_i)
        if abs(denom) <= _EPS:
            if num < -_EPS:
                return False, 0.0, 0.0
            continue
        t = num / denom
        if denom > 0.0:
            if t < t_right:
                t_right = t
        else:
            if t > t_left:
                t_left = t
        if t_left > t_right + 1e-8:
            return False, 0.0, 0.0

    if t_left > t_right:
        t_mid = 0.5 * (t_left + t_right)
        t_left = t_mid
        t_right = t_mid

    if direction_opt:
        t_opt = t_right if (opt_x * dx + opt_y * dy) > 0.0 else t_left
    else:
        t_opt = dx * (opt_x - px) + dy * (opt_y - py)
        if t_opt < t_left:
            t_opt = t_left
        elif t_opt > t_right:
            t_opt = t_right

    return True, px + t_opt * dx, py + t_opt * dy


def _linear_program_2(lines, radius, opt_x, opt_y, direction_opt):
    if direction_opt:
        rx = opt_x * radius
        ry = opt_y * radius
    else:
        n2 = opt_x * opt_x + opt_y * opt_y
        if n2 > radius * radius and n2 > _EPS:
            sc = radius / math.sqrt(n2)
            rx = opt_x * sc
            ry = opt_y * sc
        else:
            rx = opt_x
            ry = opt_y

    for i in range(len(lines)):
        px, py, dx, dy = lines[i]
        if dx * (ry - py) - dy * (rx - px) < -1e-8:
            ok, nx, ny = _linear_program_1(lines, i, radius, opt_x, opt_y, direction_opt)
            if not ok:
                return i, rx, ry
            rx, ry = nx, ny
    return len(lines), rx, ry


def _linear_program_3(lines, num_obst_lines, begin_line, radius, rx, ry):
    distance = 0.0
    n_lines = len(lines)
    for i in range(begin_line, n_lines):
        ipx, ipy, idx, idy = lines[i]
        # Violation of line i: -det(d_i, r - p_i) = det(d_i, p_i - r)
        viol = idx * (ipy - ry) - idy * (ipx - rx)
        if viol > distance + 1e-8:
            proj_lines = list(lines[:num_obst_lines])
            for j in range(num_obst_lines, i):
                jpx, jpy, jdx, jdy = lines[j]
                det_ij = idx * jdy - idy * jdx
                if abs(det_ij) <= _EPS:
                    if idx * jdx + idy * jdy > 0.0:
                        continue
                    ptx = 0.5 * (ipx + jpx)
                    pty = 0.5 * (ipy + jpy)
                else:
                    t_int = (jdx * (ipy - jpy) - jdy * (ipx - jpx)) / det_ij
                    ptx = ipx + t_int * idx
                    pty = ipy + t_int * idy
                pdx = jdx - idx
                pdy = jdy - idy
                pn = math.hypot(pdx, pdy)
                if pn > _EPS:
                    proj_lines.append((ptx, pty, pdx / pn, pdy / pn))

            # Maximize along inward-safe normal of line i: (-idy, idx)
            fail_k, cand_x, cand_y = _linear_program_2(proj_lines, radius, -idy, idx, True)
            if fail_k == len(proj_lines):
                rx, ry = cand_x, cand_y
            distance = max(0.0, idx * (ipy - ry) - idy * (ipx - rx))
    return rx, ry


def solve_2d_halfplane_qp(v_nom_x, v_nom_y, lines, vmax, num_fixed_lines=0):
    """Exact 2D minimum-intervention QP over ||v|| <= vmax and half-plane lines (px, py, dx, dy).

    Returns (vx, vy, feasible_bool).
    If `lines` is infeasible (e.g., pinched between opposing barriers), solves the exact RVO2
    minimax-violation projection (`_linear_program_3`), relaxing `num_fixed_lines` to 0 if even
    the fixed subset is mutually inconsistent. Always returns finite velocity within ||v|| <= vmax.
    """
    if not (math.isfinite(v_nom_x) and math.isfinite(v_nom_y) and math.isfinite(vmax)) or vmax <= 0.0:
        return 0.0, 0.0, True
    if not lines:
        nrm = math.hypot(v_nom_x, v_nom_y)
        if nrm > vmax:
            s = vmax / nrm
            return v_nom_x * s, v_nom_y * s, True
        return float(v_nom_x), float(v_nom_y), True

    fail_line, rx, ry = _linear_program_2(lines, vmax, float(v_nom_x), float(v_nom_y), False)
    if fail_line == len(lines):
        return rx, ry, True

    n_fix = max(0, min(int(num_fixed_lines), fail_line))
    if fail_line < num_fixed_lines:
        # Even static constraints are mutually pinched -> relax all to minimax escape
        n_fix = 0
        rx, ry = _linear_program_3(lines, 0, 0, vmax, 0.0, 0.0)
    else:
        rx, ry = _linear_program_3(lines, n_fix, fail_line, vmax, rx, ry)

    if not (math.isfinite(rx) and math.isfinite(ry)):
        return 0.0, 0.0, False
    nrm = math.hypot(rx, ry)
    if nrm > vmax + 1e-9:
        s = vmax / nrm
        rx *= s
        ry *= s
    return rx, ry, False


# ======================================================================
# Module 2: Minimum-Intervention 2D Braking-Aware CBF-QP Safety Filter
# ======================================================================

class CbfQpSafetyFilter(object):
    """Closed-form / exact 2D half-plane CBF-QP safety filter (Python 3.6 + NumPy).

    Enforces stopping-distance Control Barrier Functions (Ames et al. ECC 2019; Singletary et al.
    IROS 2021 / IEEE RA-L 2022) for every nearby obstacle ray (and optional geofence + ORCA lines):
        h_k(p) = r_k - r_s
        u_k . v <= min(gamma * h_k, sqrt((a_b * tau)^2 + 2 * a_b * h_k) - a_b * tau)   (r_k > r_s)
        u_k . v <= -gamma_rec * (r_s - r_k) - rec_bias                                  (r_k <= r_s)
    Equivalently: (-u_k) . v >= -v_in_max(r_k).
    Unlike scalar braking or APF repulsion, CBF-QP removes ONLY the unsafe inward normal component,
    preserving 100% of safe tangential velocity and solving multi-wall corners simultaneously.
    """

    def __init__(self, hard_standoff=0.92, gamma=1.15, brake_accel=1.25, obs_delay_s=0.22,
                 gamma_rec=0.85, rec_bias=0.0, active_margin_m=0.85, sector_reduce_deg=10.0):
        self.hard_standoff = float(hard_standoff)
        self.gamma = float(gamma)
        self.brake_accel = max(0.2, float(brake_accel))
        self.obs_delay_s = max(0.0, float(obs_delay_s))
        self.gamma_rec = float(gamma_rec)
        self.rec_bias = float(rec_bias)
        self.active_margin_m = float(active_margin_m)
        self.sector_reduce_deg = float(sector_reduce_deg)

        # Precompute heading-frame FLU unit vectors matching rp.SafetyShield (32 depth + 32 lidar)
        self._az_flu = np.concatenate([rp.DEPTH_AZ, rp.LIDAR_AZ]).astype(np.float64)
        self._dx_flu = np.cos(self._az_flu)
        self._dy_flu = np.sin(self._az_flu)

        # Precompute 72x5 deg body-FRD cos/sin for fast yaw rotation (zero trig per tick)
        self._bin_angles_frd = np.radians(np.arange(OBS_NB, dtype=np.float64) * 5.0)
        self._cos_frd = np.cos(self._bin_angles_frd)
        self._sin_frd = np.sin(self._bin_angles_frd)

    def _v_in_max(self, r_m, standoff=None):
        """Maximum safe inward speed (m/s) toward an obstacle at range r_m."""
        rs = self.hard_standoff if standoff is None else standoff
        h = r_m - rs
        if h > 0.0:
            a_b = self.brake_accel
            a_tau = a_b * self.obs_delay_s
            v_brk = math.sqrt(a_tau * a_tau + 2.0 * a_b * h) - a_tau
            v_lin = self.gamma * h
            return v_brk if v_brk < v_lin else v_lin
        # Already encroached inside standoff -> gentle outward recovery
        return -self.gamma_rec * (-h) - self.rec_bias

    def _build_lines_from_rays(self, ux_arr, uy_arr, r_arr, vmax, standoff=None):
        """Convert active obstacle rays into deduplicated half-plane constraints."""
        rs = self.hard_standoff if standoff is None else standoff
        # Activation cutoff: beyond stopping distance + margin, constraint can never bind at ||v||<=vmax
        stop_d = (vmax * vmax) / (2.0 * self.brake_accel) + vmax * self.obs_delay_s
        r_cut = rs + max(stop_d + 0.25, self.active_margin_m)
        idx = np.flatnonzero((r_arr > 0.05) & (r_arr < r_cut))
        if idx.size == 0:
            return []

        # Keep tightest ray per angular bucket (reduces redundant parallel lines -> faster & cleaner QP)
        if self.sector_reduce_deg > 0.0 and idx.size > 16:
            order = idx[np.argsort(r_arr[idx])]
            cos_dedup = math.cos(math.radians(self.sector_reduce_deg))
            kept_u = []
            lines = []
            for k in order:
                ux = float(ux_arr[k])
                uy = float(uy_arr[k])
                rk = float(r_arr[k])
                dup = False
                for kux, kuy, kr in kept_u:
                    if ux * kux + uy * kuy >= cos_dedup and rk >= kr - 0.02:
                        dup = True
                        break
                if dup:
                    continue
                kept_u.append((ux, uy, rk))
                v_in = self._v_in_max(rk, standoff=rs)
                ln = make_halfplane(-ux, -uy, -v_in)
                if ln is not None:
                    lines.append(ln)
            return lines

        order = idx[np.argsort(r_arr[idx])]
        lines = []
        for k in order:
            ux = float(ux_arr[k])
            uy = float(uy_arr[k])
            v_in = self._v_in_max(float(r_arr[k]), standoff=rs)
            ln = make_halfplane(-ux, -uy, -v_in)
            if ln is not None:
                lines.append(ln)
        return lines

    def filter_vel(self, vel_h, depth_bins=None, lidar_bins_m=None, vmax=1.0, extra_lines=()):
        """Drop-in replacement for rl_policy_np.SafetyShield.filter_vel (heading FLU frame).

        Returns (safe_vel_h (2,) float32, min_range_m, room_m, active_bool).
        """
        vmax_f = max(0.0, float(vmax)) if math.isfinite(float(vmax)) else 0.0
        vh_raw = np.asarray(vel_h, dtype=np.float64).ravel()
        if vh_raw.size >= 2 and math.isfinite(vh_raw[0]) and math.isfinite(vh_raw[1]):
            vx_nom, vy_nom = float(vh_raw[0]), float(vh_raw[1])
        else:
            vx_nom, vy_nom = 0.0, 0.0

        dr = rp._shield_bins(depth_bins, rp.N_DEPTH).astype(np.float64)
        lr = rp._shield_bins(lidar_bins_m, rp.N_LIDAR).astype(np.float64)
        ranges = np.concatenate([dr, lr])
        near_r = float(np.min(ranges)) if ranges.size > 0 else 10.0

        static_lines = self._build_lines_from_rays(self._dx_flu, self._dy_flu, ranges, vmax_f)
        all_lines = list(static_lines)
        if extra_lines:
            all_lines.extend(extra_lines)

        vx, vy, _ = solve_2d_halfplane_qp(
            vx_nom, vy_nom, all_lines, vmax_f, num_fixed_lines=len(static_lines)
        )
        diff = math.hypot(vx - vx_nom, vy - vy_nom)
        active = bool(diff > 1e-3)
        room = max(0.0, near_r - self.hard_standoff)
        return np.array([vx, vy], dtype=np.float32), near_r, room, active

    def filter_vel_ned(self, v_nom_ned, yaw, bins72, vmax, extra_lines=(),
                       static_pts_ned=None, pos_ne=None, mask_bins=None,
                       geofence_center_ne=None, geofence_radius_m=None):
        """World-NED CBF-QP + optional extra (e.g. ORCA) half-planes + grid-memory obstacles + geofence.

        Returns (v_out_ned (2,) float64, emerg_bool, unk_block_bool, active_bool).
        """
        vmax_f = max(0.0, float(vmax)) if math.isfinite(float(vmax)) else 0.0
        vn_nom = float(v_nom_ned[0]) if math.isfinite(float(v_nom_ned[0])) else 0.0
        ve_nom = float(v_nom_ned[1]) if math.isfinite(float(v_nom_ned[1])) else 0.0

        if bins72 is None or len(bins72) != OBS_NB:
            return np.zeros(2, dtype=np.float64), False, True, True

        b = np.asarray(bins72, dtype=np.float64)
        cy = math.cos(float(yaw))
        sy = math.sin(float(yaw))
        ux = cy * self._cos_frd - sy * self._sin_frd
        uy = sy * self._cos_frd + cy * self._sin_frd
        has_unk = bool((not np.all(np.isfinite(b))) or (float(np.max(b)) >= OBS_UNKNOWN - 0.5))
        if has_unk:
            is_unk = (~np.isfinite(b)) | (b >= OBS_UNKNOWN - 0.5)
            r_m = np.where(is_unk, np.inf, b * 0.01)
        else:
            is_unk = None
            r_m = b * 0.01

        # When ORCA dynamic avoidance is active in a narrow corridor, allow tucking slightly closer
        # to stationary walls (0.72 m -> still >= 0.32 m physical wall margin) AND balance static
        # vs dynamic constraints symmetrically in LP3 so a 1.2 m/s human is NEVER sacrificed!
        eff_rs = min(self.hard_standoff, 0.72) if extra_lines else self.hard_standoff

        if mask_bins is not None:
            m_arr = np.asarray(mask_bins, dtype=np.bool_)
            r_m = np.where(m_arr & (r_m >= eff_rs), np.inf, r_m)

        # Fast path: stationary hover with no close obstacle and no dynamic bystander
        sp_nom = math.hypot(vn_nom, ve_nom)
        near_r = float(np.min(r_m)) if (not has_unk or np.any(np.isfinite(r_m))) else 99.0
        if sp_nom <= 1e-4 and (not extra_lines) and near_r >= eff_rs and (not has_unk):
            return np.zeros(2, dtype=np.float64), False, False, False

        # Check unknown-sector directly ahead of commanded velocity
        unk_block = False
        if sp_nom > 1e-4 and has_unk:
            uh_n = vn_nom / sp_nom
            uh_e = ve_nom / sp_nom
            along = ux * uh_n + uy * uh_e
            if np.any(is_unk & (along > 0.92)):
                return np.zeros(2, dtype=np.float64), True, True, True

        static_lines = self._build_lines_from_rays(ux, uy, r_m, vmax_f, standoff=eff_rs)

        # Optional local grid-occupied memory points
        if static_pts_ned is not None and pos_ne is not None and len(static_pts_ned) > 0:
            pts = np.asarray(static_pts_ned, dtype=np.float64)
            dn = pts[:, 0] - float(pos_ne[0])
            de = pts[:, 1] - float(pos_ne[1])
            dist = np.hypot(dn, de)
            valid = dist > 0.05
            if np.any(valid):
                g_lines = self._build_lines_from_rays(
                    dn[valid] / dist[valid], de[valid] / dist[valid], dist[valid], vmax_f, standoff=eff_rs
                )
                static_lines.extend(g_lines)

        # Optional geofence CBF: h_gf = R_gf - ||p - p_home||
        if geofence_center_ne is not None and geofence_radius_m is not None and pos_ne is not None:
            dn_h = float(pos_ne[0]) - float(geofence_center_ne[0])
            de_h = float(pos_ne[1]) - float(geofence_center_ne[1])
            r_h = math.hypot(dn_h, de_h)
            margin_gf = float(geofence_radius_m) - r_h
            if r_h > 0.1 and margin_gf < 1.2:
                v_out_max = self.gamma * margin_gf if margin_gf > 0.0 else -0.5 * (-margin_gf)
                gf_ln = make_halfplane(-dn_h / r_h, -de_h / r_h, -v_out_max)
                if gf_ln is not None:
                    static_lines.append(gf_ln)

        # Unknown-sector half-plane guards
        if has_unk:
            for k in np.flatnonzero(is_unk):
                ln_u = make_halfplane(-float(ux[k]), -float(uy[k]), 0.0)
                if ln_u is not None:
                    static_lines.append(ln_u)

        all_lines = list(static_lines)
        if extra_lines:
            all_lines.extend(extra_lines)

        # When ORCA is active, set num_fixed_lines=0 so LP3 minimax balances static wall & human!
        n_fix = 0 if extra_lines else len(static_lines)
        vn, ve, feasible = solve_2d_halfplane_qp(
            vn_nom, ve_nom, all_lines, vmax_f, num_fixed_lines=n_fix
        )
        emerg = bool((near_r < (eff_rs - 0.10)) or (not feasible))
        active = bool(math.hypot(vn - vn_nom, ve - ve_nom) > 1e-3)
        return np.array([vn, ve], dtype=np.float64), emerg, unk_block, active


# ======================================================================
# Module 3: EGO-Planner ESDF-Free {p, v} Cubic B-Spline Optimizer
# ======================================================================

class EgoBsplineOptimizer(object):
    """Lightweight EGO-Planner ESDF-free {p, v} cubic B-spline smoother (Zhou et al. RA-L 2021).

    Takes a collision-free string-pulled A* guiding path from LocalOccupancyGrid and:
      1. Resamples into M+1 uniform cubic B-spline control points Q_0..Q_M (spacing ~0.45 m).
      2. Runs fast Nesterov-accelerated gradient descent minimizing:
           J = w_s * J_smooth(Q) + w_c * J_ego_collision(Q; {p_ij, v_ij}) + w_g * J_guide(Q)
         where {p_ij, v_ij} surface anchor + repulsive normal pairs are extracted directly from
         raw occupancy cells along the line from Q_i to its A* guiding anchor (ESDF-free!).
      3. Evaluates clamped uniform cubic B-spline positions, tangents, arc lengths, and exact
         analytic curvature kappa(s) for curvature-aware speed profiling & lookahead pursuit.
      4. Verifies every sampled point stays clear of `grid.blocked` (strict safety guarantee).
    """

    def __init__(self, ctrl_spacing_m=0.45, safe_clearance_m=1.18, w_smooth=1.0, w_coll=14.0,
                 w_guide=0.18, max_iters=8, step_size=0.06, sample_ds_m=0.10):
        self.ctrl_spacing_m = float(ctrl_spacing_m)
        self.safe_clearance_m = float(safe_clearance_m)
        self.w_smooth = float(w_smooth)
        self.w_coll = float(w_coll)
        self.w_guide = float(w_guide)
        self.max_iters = int(max_iters)
        self.step_size = float(step_size)
        self.sample_ds_m = float(sample_ds_m)

    def _resample_polyline(self, pts):
        """Arc-length resample polyline [(n,e), ...] into uniform control points Q (M+1, 2)."""
        arr = np.asarray(pts, dtype=np.float64)
        if len(arr) < 2:
            return arr.copy()
        diffs = np.diff(arr, axis=0)
        seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
        keep = np.concatenate([[True], seg_l > 1e-4])
        arr = arr[keep]
        if len(arr) < 2:
            return arr.copy()
        diffs = np.diff(arr, axis=0)
        seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate([[0.0], np.cumsum(seg_l)])
        total = float(cum[-1])
        if total < 1e-3:
            return arr[[0, -1]].copy()
        n_ctrl = max(4, min(22, int(math.ceil(total / self.ctrl_spacing_m)) + 1))
        s_grid = np.linspace(0.0, total, n_ctrl)
        qn = np.interp(s_grid, cum, arr[:, 0])
        qe = np.interp(s_grid, cum, arr[:, 1])
        return np.column_stack([qn, qe])

    def _extract_bbox_occ(self, grid, guide):
        """Extract raw occupied cell world coordinates in the polyline bounding box ONCE (ESDF-free!)."""
        if grid is None:
            return None
        res = grid.res
        pad = self.safe_clearance_m + 0.60
        n_min = float(np.min(guide[:, 0])) - pad
        n_max = float(np.max(guide[:, 0])) + pad
        e_min = float(np.min(guide[:, 1])) - pad
        e_max = float(np.max(guide[:, 1])) + pad
        i0, j0 = grid.world_to_cell(n_min, e_min)
        i1, j1 = grid.world_to_cell(n_max, e_max)
        n = grid.n_cells
        i0 = max(0, min(n, i0))
        i1 = max(0, min(n, i1 + 1))
        j0 = max(0, min(n, j0))
        j1 = max(0, min(n, j1 + 1))
        if i0 >= i1 or j0 >= j1:
            return None
        sub = grid.occ[i0:i1, j0:j1] >= np.float32(grid.cfg.occ_thresh)
        if not np.any(sub):
            return None
        oi, oj = np.nonzero(sub)
        o0 = float(grid.origin[0]) - grid.half
        o1 = float(grid.origin[1]) - grid.half
        return np.column_stack([
            o0 + (i0 + oi).astype(np.float64) * res,
            o1 + (j0 + oj).astype(np.float64) * res,
        ])

    def _eval_clamped_cubic_bspline(self, ctrl):
        """Evaluate clamped uniform cubic B-spline positions, tangents, arc lengths & curvatures."""
        m = len(ctrl)
        if m < 2:
            return ctrl.copy(), np.zeros(len(ctrl)), np.zeros(len(ctrl))
        if m == 2:
            d = ctrl[1] - ctrl[0]
            L = float(np.hypot(d[0], d[1]))
            n_s = max(2, int(math.ceil(L / self.sample_ds_m)) + 1)
            t = np.linspace(0.0, 1.0, n_s)
            pts = ctrl[0][None, :] + t[:, None] * d[None, :]
            return pts, t * L, np.zeros(n_s, dtype=np.float64)

        cp = np.vstack([ctrl[0], ctrl[0], ctrl, ctrl[-1], ctrl[-1]])
        n_segs = len(cp) - 3
        samples_per_seg = max(3, int(math.ceil(self.ctrl_spacing_m / self.sample_ds_m)))
        u = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)
        om = 1.0 - u
        B = np.column_stack([
            (om ** 3) / 6.0,
            (3.0 * u ** 3 - 6.0 * u ** 2 + 4.0) / 6.0,
            (-3.0 * u ** 3 + 3.0 * u ** 2 + 3.0 * u + 1.0) / 6.0,
            (u ** 3) / 6.0,
        ])
        dB = np.column_stack([
            -0.5 * (om ** 2),
            1.5 * u ** 2 - 2.0 * u,
            -1.5 * u ** 2 + u + 0.5,
            0.5 * u ** 2,
        ])
        ddB = np.column_stack([
            om,
            3.0 * u - 2.0,
            -3.0 * u + 1.0,
            u,
        ])
        # Vectorized batched evaluation across all n_segs segments at once (0 Python loop!)
        idx4 = np.arange(n_segs)[:, None] + np.arange(4)[None, :]
        P_all = cp[idx4]  # (n_segs, 4, 2)
        pos = np.einsum("su,nud->nsd", B, P_all).reshape(-1, 2)
        vel = np.einsum("su,nud->nsd", dB, P_all).reshape(-1, 2)
        acc = np.einsum("su,nud->nsd", ddB, P_all).reshape(-1, 2)
        cross = np.abs(vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0])
        v2 = vel[:, 0] ** 2 + vel[:, 1] ** 2
        kap_body = cross / np.power(np.maximum(v2, 1e-6), 1.5)

        pts = np.vstack([pos, ctrl[-1:]])
        kap = np.concatenate([kap_body, np.array([0.0], dtype=np.float64)])
        diffs = np.diff(pts, axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        return pts, arc, kap

    def _curve_is_clear(self, grid, pts):
        """Fast check that every sampled point on the B-spline is outside grid.blocked."""
        n = grid.n_cells
        bf = grid._blocked_flat
        inv_res = 1.0 / grid.res
        o0 = float(grid.origin[0]) - grid.half
        o1 = float(grid.origin[1]) - grid.half
        _floor = math.floor
        for k in range(1, len(pts) - 1):
            ci = int(_floor((float(pts[k, 0]) - o0) * inv_res + 0.5))
            cj = int(_floor((float(pts[k, 1]) - o1) * inv_res + 0.5))
            if 0 <= ci < n and 0 <= cj < n and bf[ci * n + cj]:
                return False
        return True

    def optimize(self, start_ne, astar_waypoints, grid):
        """Smooth an A* polyline into a collision-free cubic B-spline with analytic curvature.

        Vectorized ESDF-free {p_ij, v_ij} extraction (Zhou et al. RA-L 2021) runs in ~0.25 ms!
        Returns dict: {"pts": (K,2), "arc": (K,), "kappa": (K,), "ctrl": (M,2), "fallback": bool}.
        """
        poly = [tuple(start_ne)] + [tuple(w) for w in astar_waypoints]
        guide = self._resample_polyline(poly)
        m = len(guide)
        if m <= 2:
            pts, arc, kap = self._eval_clamped_cubic_bspline(guide)
            return {"pts": pts, "arc": arc, "kappa": kap, "ctrl": guide, "fallback": False}

        obs_pts = self._extract_bbox_occ(grid, guide)
        Q = guide.copy()
        V = np.zeros_like(Q)
        sf = self.safe_clearance_m
        sf2 = sf * sf
        mu = 0.55
        ws2 = 2.0 * self.w_smooth

        for _ in range(self.max_iters):
            Q_look = Q + mu * V
            Q_look[0] = guide[0]
            Q_look[-1] = guide[-1]
            grad = np.zeros_like(Q)

            # 1. Elastic-band / acceleration smoothness gradient
            d2 = Q_look[2:] - 2.0 * Q_look[1:-1] + Q_look[:-2]
            grad[1:-1] += (-2.0 * ws2) * d2
            if m > 3:
                grad[1:-2] += ws2 * d2[1:]
                grad[2:-1] += ws2 * d2[:-1]

            # 2. Gentle tether to A* guiding path
            grad[1:-1] += (2.0 * self.w_guide) * (Q_look[1:-1] - guide[1:-1])

            # 3. Vectorized ESDF-free EGO-Planner {p_ij, v_ij} C^2 cubic collision penalty
            if obs_pts is not None and len(obs_pts) > 0:
                Qi = Q_look[1:-1]          # (m-2, 2)
                Gi = guide[1:-1]           # (m-2, 2)
                dn = Qi[:, 0:1] - obs_pts[None, :, 0]
                de = Qi[:, 1:2] - obs_pts[None, :, 1]
                d2_mat = dn * dn + de * de
                k_min = np.argmin(d2_mat, axis=1)
                d_min = np.sqrt(d2_mat[np.arange(m - 2), k_min])
                active = d_min < sf
                if np.any(active):
                    ai = np.flatnonzero(active)
                    p_ij = obs_pts[k_min[ai]]  # (na, 2)
                    q_a = Qi[ai]
                    g_a = Gi[ai]
                    d_a = d_min[ai]
                    diff_q = q_a - p_ij
                    diff_g = g_a - p_ij
                    g_nrm = np.hypot(diff_g[:, 0], diff_g[:, 1])
                    # Default push direction away from nearest surface point p_ij
                    v_ij = np.where(
                        (d_a[:, None] > 1e-4),
                        diff_q / np.maximum(d_a[:, None], 1e-6),
                        diff_g / np.maximum(g_nrm[:, None], 1e-6),
                    )
                    # Topologically consistent EGO-Planner guide check: if q_a penetrated or flipped
                    # past obstacle relative to safe A* anchor g_a, orient v_ij toward g_a!
                    dot_g = v_ij[:, 0] * diff_g[:, 0] + v_ij[:, 1] * diff_g[:, 1]
                    use_g = (g_nrm > 1e-4) & ((d_a < 0.25) | (dot_g < 0.0))
                    if np.any(use_g):
                        v_ij[use_g] = diff_g[use_g] / g_nrm[use_g, None]
                    d_ij = diff_q[:, 0] * v_ij[:, 0] + diff_q[:, 1] * v_ij[:, 1]
                    c_ij = sf - d_ij
                    pos_c = c_ij > 0.0
                    if np.any(pos_c):
                        ci_p = c_ij[pos_c]
                        dc = np.where(ci_p <= sf, 3.0 * ci_p * ci_p, 6.0 * sf * ci_p - 3.0 * sf2)
                        grad[1 + ai[pos_c]] -= (self.w_coll * dc)[:, None] * v_ij[pos_c]

            gn = np.hypot(grad[:, 0], grad[:, 1])
            cap = np.where(gn > 4.0, 4.0 / np.maximum(gn, 1e-9), 1.0)
            step = -self.step_size * (grad * cap[:, None])
            V = mu * V + step
            V[0] = 0.0
            V[-1] = 0.0
            Q = Q + V
            Q[0] = guide[0]
            Q[-1] = guide[-1]

        pts, arc, kap = self._eval_clamped_cubic_bspline(Q)
        if grid is not None and not self._curve_is_clear(grid, pts):
            for alpha in (0.5, 0.25, 0.0):
                Qb = alpha * Q + (1.0 - alpha) * guide
                pts_b, arc_b, kap_b = self._eval_clamped_cubic_bspline(Qb)
                if alpha == 0.0 or self._curve_is_clear(grid, pts_b):
                    return {"pts": pts_b, "arc": arc_b, "kappa": kap_b, "ctrl": Qb, "fallback": True}
        return {"pts": pts, "arc": arc, "kappa": kap, "ctrl": Q, "fallback": False}


# ======================================================================
# Module 4: ORCA Dynamic-Bystander Avoidance + 10 Hz Lidar Cluster Tracker
# ======================================================================

class OrcaDynamicFilter(object):
    """Non-cooperative 2D ORCA velocity-obstacle half-plane generator (van den Berg et al. 2011).

    Configured with responsibility w = 1.0 (default) so the quadcopter assumes 100% collision
    avoidance responsibility against walking humans / bystanders who do not reciprocate.
    Generated half-planes plug directly into `solve_2d_halfplane_qp` alongside static CBF lines!
    """

    def __init__(self, drone_radius=0.40, dyn_margin=0.50, time_horizon=2.8,
                 responsibility=1.0, resolve_dt=0.30, max_range_m=6.5):
        self.drone_radius = float(drone_radius)
        self.dyn_margin = float(dyn_margin)
        self.time_horizon = max(0.5, float(time_horizon))
        self.responsibility = float(responsibility)
        self.resolve_dt = max(0.10, float(resolve_dt))
        self.max_range_m = float(max_range_m)
        # Per-track side-commitment memory for head-on symmetry breaking (prevents left/right chatter)
        self._side_mem = {}

    def reset(self):
        self._side_mem.clear()

    def build_lines(self, pos_ne, vel_ne, dynamic_obs, v_nom_ne=None):
        """Return list of RVO2 half-plane tuples (px, py, dx, dy) in world NED for moving obstacles.

        dynamic_obs: iterable of dicts or tuples (pn, pe, vn, ve, radius_m[, track_id]).
        """
        lines = []
        pa_n = float(pos_ne[0])
        pa_e = float(pos_ne[1])
        va_n = float(vel_ne[0])
        va_e = float(vel_ne[1])
        inv_tau = 1.0 / self.time_horizon
        inv_res = 1.0 / self.resolve_dt
        active_ids = set()

        for idx, ob in enumerate(dynamic_obs):
            if isinstance(ob, dict):
                bn = float(ob["pn"])
                be = float(ob["pe"])
                bvn = float(ob["vn"])
                bve = float(ob["ve"])
                br = float(ob.get("r", 0.30))
                tid = ob.get("id", idx)
            else:
                bn, be, bvn, bve, br = float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3]), float(ob[4])
                tid = ob[5] if len(ob) > 5 else idx

            rel_n = bn - pa_n
            rel_e = be - pa_e
            dist_sq = rel_n * rel_n + rel_e * rel_e
            if dist_sq > self.max_range_m * self.max_range_m:
                continue
            active_ids.add(tid)

            comb_r = self.drone_radius + br + self.dyn_margin
            comb_r_sq = comb_r * comb_r
            vrel_n = va_n - bvn
            vrel_e = va_e - bve

            if dist_sq > comb_r_sq:
                # Non-penetrating: project v_rel onto boundary of truncated VO^tau
                wn = vrel_n - inv_tau * rel_n
                we = vrel_e - inv_tau * rel_e
                w_len_sq = wn * wn + we * we
                dot_prod = wn * rel_n + we * rel_e

                if dot_prod < 0.0 and (dot_prod * dot_prod > comb_r_sq * w_len_sq):
                    # Closest point is on the cutoff circle
                    w_len = math.sqrt(max(w_len_sq, _EPS))
                    uwn = wn / w_len
                    uwe = we / w_len
                    # Normal is (uwn, uwe) -> line dir is (uwe, -uwn)
                    dx, dy = uwe, -uwn
                    mag = comb_r * inv_tau - w_len
                    un, ue = mag * uwn, mag * uwe
                else:
                    # Closest point is on one of the two tangent legs
                    leg = math.sqrt(max(0.0, dist_sq - comb_r_sq))
                    det_pw = rel_n * we - rel_e * wn
                    # Symmetry breaking with per-track hysteresis for exact head-on approaches
                    prev_side = self._side_mem.get(tid, 0)
                    if abs(det_pw) < 0.12 * math.sqrt(dist_sq):
                        if prev_side != 0:
                            choose_left = (prev_side > 0)
                        elif v_nom_ne is not None:
                            det_nom = rel_n * (float(v_nom_ne[1]) - bve) - rel_e * (float(v_nom_ne[0]) - bvn)
                            choose_left = (det_nom >= 0.0)
                        else:
                            choose_left = True
                    else:
                        choose_left = (det_pw > 0.0)
                    self._side_mem[tid] = 1 if choose_left else -1

                    inv_d2 = 1.0 / dist_sq
                    if choose_left:
                        dx = (rel_n * leg - rel_e * comb_r) * inv_d2
                        dy = (rel_n * comb_r + rel_e * leg) * inv_d2
                    else:
                        dx = -(rel_n * leg + rel_e * comb_r) * inv_d2
                        dy = -(-rel_n * comb_r + rel_e * leg) * inv_d2
                    proj = vrel_n * dx + vrel_e * dy
                    un = proj * dx - vrel_n
                    ue = proj * dy - vrel_e
            else:
                # Penetrating inflated buffer -> smooth separation over resolve_dt
                wn = vrel_n - inv_res * rel_n
                we = vrel_e - inv_res * rel_e
                w_len = math.hypot(wn, we)
                if w_len > 1e-6:
                    uwn, uwe = wn / w_len, we / w_len
                else:
                    d_now = math.hypot(rel_n, rel_e)
                    if d_now > 1e-6:
                        uwn, uwe = -rel_n / d_now, -rel_e / d_now
                    else:
                        uwn, uwe = -1.0, 0.0
                dx, dy = uwe, -uwn
                mag = comb_r * inv_res - w_len
                un, ue = mag * uwn, mag * uwe

            # Half-plane point: v_A + responsibility * u (w=1.0 for non-cooperative human!)
            px = va_n + self.responsibility * un
            py = va_e + self.responsibility * ue
            lines.append((px, py, dx, dy))

        # Prune stale side-commitment entries
        for old_id in list(self._side_mem.keys()):
            if old_id not in active_ids:
                self._side_mem.pop(old_id, None)
        return lines


class LidarBystanderTracker(object):
    """Lightweight 10 Hz 2D lidar moving-bystander detector & alpha-beta tracker (< 0.10 ms).

    Segments 72x5 deg obstacle_px4 scans in world NED into compact clusters (width <= 1.15 m,
    rejecting room walls), tracks centroids with an alpha-beta filter, and emits confirmed moving
    tracks (`speed >= min_speed_ms`, `age >= min_hits`) plus the 72-bin mask of dynamic bins so
    moving people neither pollute the static occupancy map nor confuse static CBF.
    """

    def __init__(self, max_range_m=6.5, cluster_gap_m=0.52, max_width_m=1.15,
                 assoc_gate_m=0.75, alpha=0.65, beta=0.48, min_speed_ms=0.35,
                 min_hits=2, max_miss_s=0.45):
        self.max_range_m = float(max_range_m)
        self.cluster_gap_m = float(cluster_gap_m)
        self.max_width_m = float(max_width_m)
        self.assoc_gate_m = float(assoc_gate_m)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.min_speed_ms = float(min_speed_ms)
        self.min_hits = int(min_hits)
        self.max_miss_s = float(max_miss_s)
        self._bin_angles = np.radians(np.arange(OBS_NB, dtype=np.float64) * 5.0)
        self._tracks = {}
        self._next_id = 1
        self._last_t = None

    def reset(self):
        self._tracks.clear()
        self._next_id = 1
        self._last_t = None

    def _cluster_scan(self, pos_ne, yaw, bins72):
        b = np.asarray(bins72, dtype=np.float64)
        valid = np.isfinite(b) & (b > 15.0) & (b < OBS_UNKNOWN - 0.5) & (b * 0.01 < self.max_range_m)
        if not np.any(valid):
            return []
        angles = float(yaw) + self._bin_angles
        r_m = b * 0.01
        pn = float(pos_ne[0]) + r_m * np.cos(angles)
        pe = float(pos_ne[1]) + r_m * np.sin(angles)

        # Group contiguous valid bins separated by <= cluster_gap_m (wrap 71 -> 0)
        clusters = []
        cur = []
        for k in range(OBS_NB):
            if not valid[k]:
                if cur:
                    clusters.append(cur)
                    cur = []
                continue
            if not cur:
                cur = [k]
            else:
                pk = cur[-1]
                if math.hypot(float(pn[k] - pn[pk]), float(pe[k] - pe[pk])) <= self.cluster_gap_m:
                    cur.append(k)
                else:
                    clusters.append(cur)
                    cur = [k]
        if cur:
            clusters.append(cur)

        # Merge wrap-around cluster if bin 0 and bin 71 belong to same object
        if len(clusters) >= 2 and clusters[0][0] == 0 and clusters[-1][-1] == OBS_NB - 1:
            if math.hypot(float(pn[0] - pn[OBS_NB - 1]), float(pe[0] - pe[OBS_NB - 1])) <= self.cluster_gap_m:
                clusters[0] = clusters[-1] + clusters[0]
                clusters.pop()

        out = []
        for cl in clusters:
            if len(cl) < 2:
                continue
            k0, k1 = cl[0], cl[-1]
            width = math.hypot(float(pn[k1] - pn[k0]), float(pe[k1] - pe[k0]))
            if width > self.max_width_m:
                continue  # static wall / large partition
            # Correct centroid slightly behind front-arc hits toward cylinder center (+0.18 m along ray)
            cn_arc = float(np.mean(pn[cl]))
            ce_arc = float(np.mean(pe[cl]))
            dn_c = cn_arc - float(pos_ne[0])
            de_c = ce_arc - float(pos_ne[1])
            d_c = math.hypot(dn_c, de_c)
            r_est = max(0.24, min(0.42, 0.5 * width + 0.08))
            if d_c > 0.15:
                cn = cn_arc + (dn_c / d_c) * (0.55 * r_est)
                ce = ce_arc + (de_c / d_c) * (0.55 * r_est)
            else:
                cn, ce = cn_arc, ce_arc
            out.append({"pn": cn, "pe": ce, "r": r_est, "bins": cl})
        return out

    def update(self, t, pos_ne, yaw, bins72):
        """Update tracker on a new scan; returns (confirmed_dyn_obs_list, dynamic_bin_mask_72)."""
        t_f = float(t)
        if self._last_t is not None and abs(t_f - self._last_t) < 0.06:
            # Reuse tracks between 10 Hz lidar updates (no duplicate finite-diff on identical scan!)
            return self.current_obstacles(t_f), self._last_mask.copy()

        dt = (t_f - self._last_t) if (self._last_t is not None and 0.04 < (t_f - self._last_t) < 1.0) else 0.10
        self._last_t = t_f

        meas = self._cluster_scan(pos_ne, yaw, bins72)
        mask = np.zeros(OBS_NB, dtype=np.bool_)

        # Predict existing tracks forward
        preds = {}
        for tid, tr in self._tracks.items():
            preds[tid] = (tr["pn"] + tr["vn"] * dt, tr["pe"] + tr["ve"] * dt)

        used_meas = set()
        # Greedy nearest-neighbor association (prioritize already-confirmed moving tracks)
        track_ids = sorted(self._tracks.keys(), key=lambda i: (-self._tracks[i]["hits"], i))
        for tid in track_ids:
            pr_n, pr_e = preds[tid]
            best_j = -1
            best_d = self.assoc_gate_m
            for j, m in enumerate(meas):
                if j in used_meas:
                    continue
                d = math.hypot(m["pn"] - pr_n, m["pe"] - pr_e)
                if d < best_d:
                    best_d = d
                    best_j = j
            tr = self._tracks[tid]
            if best_j >= 0:
                used_meas.add(best_j)
                m = meas[best_j]
                rn = m["pn"] - pr_n
                re = m["pe"] - pr_e
                if tr["hits"] == 1:
                    # First pair of scans: direct finite-difference velocity init
                    tr["vn"] = (m["pn"] - tr["pn"]) / dt
                    tr["ve"] = (m["pe"] - tr["pe"]) / dt
                    tr["pn"] = m["pn"]
                    tr["pe"] = m["pe"]
                else:
                    tr["pn"] = pr_n + self.alpha * rn
                    tr["pe"] = pr_e + self.alpha * re
                    tr["vn"] = tr["vn"] + (self.beta / dt) * rn
                    tr["ve"] = tr["ve"] + (self.beta / dt) * re
                # Clamp implausible velocity spikes (> 3.0 m/s)
                v_sp = math.hypot(tr["vn"], tr["ve"])
                if v_sp > 3.0:
                    sc = 3.0 / v_sp
                    tr["vn"] *= sc
                    tr["ve"] *= sc
                tr["r"] = 0.7 * tr["r"] + 0.3 * m["r"]
                tr["hits"] += 1
                tr["last_seen"] = t_f
                tr["bins"] = m["bins"]
            else:
                # Coast briefly
                tr["pn"], tr["pe"] = pr_n, pr_e
                tr["bins"] = ()

        # Spawn new tracks for unmatched compact clusters
        for j, m in enumerate(meas):
            if j in used_meas:
                continue
            self._tracks[self._next_id] = {
                "id": self._next_id,
                "pn": m["pn"],
                "pe": m["pe"],
                "vn": 0.0,
                "ve": 0.0,
                "r": m["r"],
                "hits": 1,
                "last_seen": t_f,
                "bins": m["bins"],
            }
            self._next_id += 1

        # Prune stale tracks & build dynamic mask
        for tid in list(self._tracks.keys()):
            if (t_f - self._tracks[tid]["last_seen"]) > self.max_miss_s:
                self._tracks.pop(tid, None)

        dyn = self.current_obstacles(t_f)
        for ob in dyn:
            tr = self._tracks.get(ob["id"])
            if tr:
                for bk in tr["bins"]:
                    mask[bk] = True
                    # Also mask 1-bin edge halo to prevent smearing moving edges into static grid
                    mask[(bk - 1) % OBS_NB] = True
                    mask[(bk + 1) % OBS_NB] = True
        self._last_mask = mask
        return dyn, mask

    def current_obstacles(self, t_now):
        out = []
        for tid, tr in self._tracks.items():
            if tr["hits"] >= self.min_hits:
                spd = math.hypot(tr["vn"], tr["ve"])
                if spd >= self.min_speed_ms:
                    dt_c = max(0.0, float(t_now) - tr["last_seen"])
                    out.append({
                        "id": tid,
                        "pn": tr["pn"] + tr["vn"] * dt_c,
                        "pe": tr["pe"] + tr["ve"] * dt_c,
                        "vn": tr["vn"],
                        "ve": tr["ve"],
                        "r": tr["r"],
                    })
        return out


# ======================================================================
# Module 5: Upgraded Controllers (EgoBsplineMissionNav & CbfOrcaGeneralNav)
# ======================================================================

def _purge_dynamic_from_depth_mem(depth_mem, dyn_obs):
    """Remove any DepthObstacleMemory cells stamped by a now-confirmed moving bystander."""
    if depth_mem is None or depth_mem.count <= 0 or not dyn_obs:
        return
    c = depth_mem.count
    n_arr = depth_mem._n[:c]
    e_arr = depth_mem._e[:c]
    drop = np.zeros(c, dtype=np.bool_)
    for ob in dyn_obs:
        rad = float(ob.get("r", 0.30)) + 0.45
        dn = n_arr - float(ob["pn"])
        de = e_arr - float(ob["pe"])
        # Also sweep 0.35 s behind track velocity to clear initial 1-2 scan pre-confirmation trail!
        pn_prev = float(ob["pn"]) - 0.30 * float(ob["vn"])
        pe_prev = float(ob["pe"]) - 0.30 * float(ob["ve"])
        dn2 = n_arr - pn_prev
        de2 = e_arr - pe_prev
        drop |= ((dn * dn + de * de) <= rad * rad) | ((dn2 * dn2 + de2 * de2) <= rad * rad)
    if np.any(drop):
        idxs = np.flatnonzero(drop)
        for i in range(idxs.size - 1, -1, -1):
            depth_mem._remove_slot(int(idxs[i]))


class EgoBsplineMissionNav(mn.MissionNav):
    """SOTA upgrade prototype over MissionNav (read-only subclass; touches ZERO production files).

    Combines 4 synergistic SOTA upgrades:
      1. EGO-Planner ESDF-free {p, v} cubic B-spline path smoothing (cached per A* replan).
      2. Curvature-aware speed profiler: lifts the blanket 0.55 m/s detour cap to full task speed
         on straight/gentle segments while smoothly slowing to sqrt(a_lat / |kappa|) in sharp turns.
      3. FASTER-inspired `depth_seen` visibility-gated yaw-while-moving + spline-lookahead yaw
         pre-rotation: flies continuously whenever travel direction is inside live +-35 deg D430
         FOV OR already swept by 3D depth in the local grid; still pauses/creeps before entering
         unseen blind corners where 0.65 m low tables could hide!
      4. Unified 2D CBF-QP (+ optional ORCA non-cooperative dynamic-bystander half-planes + local
         grid-occupied blind-zone protection) replacing scalar reactive braking.
    """

    def __init__(self, mission, planner_cfg=None, payload_hook=None, residual_guidance=None,
                 use_bspline=True, use_cbf=True, use_fast_yaw=True, use_orca=False,
                 orca_mode="lidar", a_lat_max=0.95, cbf_kw=None, orca_kw=None):
        super(EgoBsplineMissionNav, self).__init__(
            mission, planner_cfg=planner_cfg, payload_hook=payload_hook,
            residual_guidance=residual_guidance,
        )
        self.use_bspline = bool(use_bspline)
        self.use_cbf = bool(use_cbf)
        self.use_fast_yaw = bool(use_fast_yaw)
        self.use_orca = bool(use_orca)
        self.orca_mode = str(orca_mode)  # "oracle" or "lidar"
        self.a_lat_max = float(a_lat_max)

        self.bspline_opt = EgoBsplineOptimizer() if self.use_bspline else None
        ckw = dict(
            hard_standoff=float(self.cfg.reactive_hard_m),
            gamma=1.15,
            brake_accel=float(self.cfg.brake_accel_ms2),
            obs_delay_s=float(self.cfg.obs_delay_s),
        )
        if cbf_kw:
            ckw.update(cbf_kw)
        self.cbf = CbfQpSafetyFilter(**ckw) if self.use_cbf else None
        self.orca = OrcaDynamicFilter(**(orca_kw or {})) if self.use_orca else None
        self.tracker = LidarBystanderTracker() if (self.use_orca and self.orca_mode == "lidar") else None

        self._spline_cache = None
        self._spline_task_idx = -1
        self._depth_seen = None
        self._depth_cone_idx = np.arange(-7, 8, dtype=np.int32) % OBS_NB  # +-35 deg D430 FOV
        self._depth_cone_ang = np.radians(np.arange(-7, 8, dtype=np.float64) * 5.0)
        self._depth_dists = np.arange(1.35, 4.45, 0.15 * 1.25)
        self._last_depth_seen_t = -1e9
        self._dyn_obs_now = []
        self._dyn_bin_mask = None

    def _update_depth_seen(self, t, pos_ne, yaw, bins):
        """Mark cells swept by the forward +-35 deg D430 depth cone (10 Hz cadence, blind-zone safe)."""
        if self.grid is None or bins is None or len(bins) != OBS_NB:
            return
        if self._depth_seen is not None and abs(float(t) - self._last_depth_seen_t) < 0.14:
            return
        self._last_depth_seen_t = float(t)
        n = self.grid.n_cells
        if self._depth_seen is None or self._depth_seen.shape != (n, n):
            self._depth_seen = np.zeros((n, n), dtype=np.bool_)
            self._depth_dists = np.arange(1.30, 4.45, self.grid.res * 1.25)

        b = np.asarray(bins, dtype=np.float64)[self._depth_cone_idx]
        valid = np.isfinite(b) & (b > 15.0) & (b < OBS_UNKNOWN - 0.5)
        if not np.any(valid):
            return
        r_m = np.minimum(b[valid] * 0.01, 4.5) - self.grid.res
        ang = float(yaw) + self._depth_cone_ang[valid]
        ca = np.cos(ang)
        sa = np.sin(ang)
        inv_res = 1.0 / self.grid.res
        pn_c = (float(pos_ne[0]) - (float(self.grid.origin[0]) - self.grid.half)) * inv_res
        pe_c = (float(pos_ne[1]) - (float(self.grid.origin[1]) - self.grid.half)) * inv_res
        # Mark immediate visited ego bubble (< 0.75 m) + forward D430 rays outside 1.30 m blind zone
        ci0, cj0 = self.grid.world_to_cell(pos_ne[0], pos_ne[1])
        r0 = int(round(0.75 * inv_res))
        self._depth_seen[max(0, ci0 - r0):min(n, ci0 + r0 + 1), max(0, cj0 - r0):min(n, cj0 + r0 + 1)] = True

        dists = self._depth_dists
        mask = dists[None, :] <= r_m[:, None]
        if not np.any(mask):
            return
        rr, cc = np.nonzero(mask)
        dd = dists[cc] * inv_res
        ci = np.rint(pn_c + ca[rr] * dd).astype(np.int32)
        cj = np.rint(pe_c + sa[rr] * dd).astype(np.int32)
        inb = (ci >= 0) & (ci < n) & (cj >= 0) & (cj < n)
        if np.any(inb):
            self._depth_seen[ci[inb], cj[inb]] = True

    def _corridor_depth_seen(self, pos_ne, dir_ne, look_m=1.85):
        """Return True if corridor ahead [0.35 .. look_m] along dir_ne was already swept by 3D depth."""
        if self._depth_seen is None or self.grid is None:
            return False
        n = self.grid.n_cells
        inv_res = 1.0 / self.grid.res
        o0 = float(self.grid.origin[0]) - self.grid.half
        o1 = float(self.grid.origin[1]) - self.grid.half
        perp_n, perp_e = -float(dir_ne[1]), float(dir_ne[0])
        for d in (0.60, 1.00, 1.40, min(1.85, look_m)):
            for lat in (-0.30, 0.0, 0.30):
                wn = float(pos_ne[0]) + float(dir_ne[0]) * d + perp_n * lat
                we = float(pos_ne[1]) + float(dir_ne[1]) * d + perp_e * lat
                ci = int(math.floor((wn - o0) * inv_res + 0.5))
                cj = int(math.floor((we - o1) * inv_res + 0.5))
                if not (0 <= ci < n and 0 <= cj < n) or not bool(self._depth_seen[ci, cj]):
                    return False
        return True

    def _local_grid_occ_points(self, pos_ne, radius_m=1.65):
        """Extract raw occupied cells near drone (protects remembered low tables in D430 blind zone)."""
        if self.grid is None:
            return None
        ci, cj = self.grid.world_to_cell(pos_ne[0], pos_ne[1])
        rc = int(math.ceil(radius_m / self.grid.res))
        n = self.grid.n_cells
        i0, i1 = max(0, ci - rc), min(n, ci + rc + 1)
        j0, j1 = max(0, cj - rc), min(n, cj + rc + 1)
        if i0 >= i1 or j0 >= j1:
            return None
        sub = self.grid.occ[i0:i1, j0:j1] >= np.float32(self.grid.cfg.occ_thresh)
        if not np.any(sub):
            return None
        oi, oj = np.nonzero(sub)
        o0 = float(self.grid.origin[0]) - self.grid.half
        o1 = float(self.grid.origin[1]) - self.grid.half
        return np.column_stack([
            o0 + (i0 + oi).astype(np.float64) * self.grid.res,
            o1 + (j0 + oj).astype(np.float64) * self.grid.res,
        ])

    def _advance_task(self, t, events):
        self._spline_cache = None
        super(EgoBsplineMissionNav, self)._advance_task(t, events)

    def step_exec(self, obs):
        # 1. Run moving-bystander tracker BEFORE static map & depth-memory updates so moving humans
        #    never leave ghost walls in LocalOccupancyGrid or DepthObstacleMemory.
        bins = obs.get("bins")
        pos = obs.get("pos_ned")
        yaw = obs.get("yaw")
        h = obs.get("h")
        t = obs.get("t")
        self._dyn_obs_now = []
        self._dyn_bin_mask = None

        if pos is None or yaw is None or bins is None or h is None or not obs.get("fresh", True):
            return super(EgoBsplineMissionNav, self).step_exec(obs)

        pos_ne = np.array([float(pos[0]), float(pos[1])], dtype=np.float64)
        yaw_f = float(yaw)
        h_f = float(h)

        if self.use_orca:
            if self.orca_mode == "oracle":
                self._dyn_obs_now = list(obs.get("dynamic_obs") or ())
                if self._dyn_obs_now and len(bins) == OBS_NB:
                    mask = np.zeros(OBS_NB, dtype=np.bool_)
                    ang = yaw_f + self._bin_angles
                    b_m = np.asarray(bins, dtype=np.float64) * 0.01
                    for ob in self._dyn_obs_now:
                        dn = float(ob["pn"]) - pos_ne[0]
                        de = float(ob["pe"]) - pos_ne[1]
                        d_c = math.hypot(dn, de)
                        br = float(ob.get("r", 0.30))
                        if d_c > 0.1:
                            b_ang = math.atan2(de, dn)
                            half_a = math.asin(min(1.0, (br + 0.15) / max(d_c, br + 0.16))) + math.radians(6.0)
                            da = np.abs((ang - b_ang + math.pi) % (2.0 * math.pi) - math.pi)
                            mask |= (da <= half_a) & (np.abs(b_m - (d_c - br)) <= 0.65)
                    self._dyn_bin_mask = mask
            elif self.tracker is not None and obs.get("bins_fresh", True):
                self._dyn_obs_now, self._dyn_bin_mask = self.tracker.update(t, pos_ne, yaw_f, bins)

        # 2. Pass static-masked bins into MissionNav's LocalOccupancyGrid update when ORCA tracks
        #    moving bystanders (prevents ghost walls in the static map while raw_bins goes to CBF!).
        if self._dyn_bin_mask is not None and np.any(self._dyn_bin_mask):
            b_static = np.asarray(bins, dtype=np.uint16).copy()
            b_static[self._dyn_bin_mask] = 600
            obs_for_base = dict(obs)
            obs_for_base["bins"] = b_static
            obs_for_base["_raw_bins_for_cbf"] = bins
            return super(EgoBsplineMissionNav, self).step_exec(obs_for_base)

        return super(EgoBsplineMissionNav, self).step_exec(obs)

    def _step_goto(self, t, dt, task, pos_ne, pos_d, yaw, h, home, bins, events, obs):
        raw_bins = obs.get("_raw_bins_for_cbf", bins)
        if self.use_fast_yaw and obs.get("bins_fresh", True):
            self._update_depth_seen(t, pos_ne, yaw, raw_bins)

        goal_ne = np.array(self._task_goal_ned(task, home), dtype=np.float64)
        tgt_agl = float(task["agl"])
        delta_goal = goal_ne - pos_ne
        dist_goal = float(np.linalg.norm(delta_goal))
        alt_err = abs(h - tgt_agl)

        # Arrival check (identical to MissionNav)
        yaw_ok = True
        if task["yaw_policy"] == "fixed":
            tgt_yaw_final = mn.wrap_pi(math.radians(float(task["yaw_deg"])))
            yaw_ok = abs(mn.wrap_pi(tgt_yaw_final - yaw)) <= math.radians(float(task["accept_yaw_deg"]))
        if dist_goal <= float(task["accept_radius_m"]) and alt_err <= float(task["accept_alt_m"]) and yaw_ok:
            events.append("reached waypoint %d/%d (err=%.2f m)" % (self.task_idx + 1, len(self.tasks), dist_goal))
            self._advance_task(t, events)
            if self.done:
                return self._pack_action(mode="hold", phase="complete", reason="mission complete",
                                         done=True, events=events, obs=obs, wp_dist_m=0.0)
            v_cmd, yr = self._vel_filt.step([0.0, 0.0, 0.0], 0.0, dt, task["accel_ms2"], task["jerk_ms3"])
            return self._pack_action(mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                                     phase="transition", events=events, obs=obs, wp_dist_m=0.0)

        goal_dir = delta_goal / max(dist_goal, 1e-6)
        direct_polar_ok = self._polar_corridor_clear(yaw, bins, goal_dir, dist_goal)
        direct_grid_ok = self.grid.segment_clear(pos_ne, goal_ne)

        if direct_polar_ok and direct_grid_ok:
            if self._detour_active:
                events.append("direct corridor clear -> resuming straight leg")
            self._detour_active = False
            self._detour_path = []
            self._spline_cache = None
            self._blocked_since = None
        else:
            while len(self._detour_path) > 1:
                p0 = np.array(self._detour_path[0], dtype=np.float64)
                if float(np.linalg.norm(p0 - pos_ne)) < 0.50:
                    self._detour_path.pop(0)
                else:
                    break
            replan_dt = 1.0 if self._blocked_since is not None else float(self.cfg.replan_period_s)
            need_replan = ((not self._detour_path and self._blocked_since is None)
                           or ((t - self._last_replan_t) >= replan_dt))
            if not need_replan and self._detour_path:
                if not self.grid.segment_clear(pos_ne, self._detour_path[0]):
                    need_replan = True

            if need_replan:
                self._last_replan_t = t
                plan = self.grid.plan_astar(pos_ne, goal_ne, goal_tol_m=float(task["accept_radius_m"]) * 0.90)
                if plan:
                    if not self._detour_active:
                        events.append("obstacle blocking leg -> EGO B-spline detour (%d nodes)" % len(plan))
                    self._detour_path = plan
                    self._detour_active = True
                    self._blocked_since = None
                    if self.bspline_opt is not None:
                        self._spline_cache = self.bspline_opt.optimize(pos_ne, plan, self.grid)
                        self._spline_task_idx = self.task_idx
                else:
                    self._detour_path = []
                    self._spline_cache = None
                    if self._blocked_since is None:
                        self._blocked_since = t
                        events.append("no clear A* path to waypoint -> checking deadlock")

            if not self._detour_path:
                if self._blocked_since is not None and (t - self._blocked_since) >= float(self.cfg.blocked_timeout_s):
                    return self._abort_action(
                        task, "waypoint unreachable (blocked > %.1f s)" % self.cfg.blocked_timeout_s,
                        events, obs)
                vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
                v_cmd, yr = self._vel_filt.step([0.0, 0.0, vd_des], 0.0, dt,
                                                task["accel_ms2"], task["jerk_ms3"],
                                                emergency_brake=True, brake_accel=self.cfg.brake_accel_ms2)
                self.phase = "blocked"
                return self._pack_action(
                    mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
                    phase="blocked", reason="waiting for clear path", events=events,
                    obs=obs, wp_dist_m=dist_goal)

        # ---- Pure-pursuit + EGO B-spline curvature-aware velocity profiling ----
        speed_cap = float(task["speed_ms"])
        yaw_la_dir = None

        if self._detour_active and self.use_bspline and self._spline_cache is not None:
            pts = self._spline_cache["pts"]
            arc = self._spline_cache["arc"]
            kap = self._spline_cache["kappa"]
            d2 = (pts[:, 0] - pos_ne[0]) ** 2 + (pts[:, 1] - pos_ne[1]) ** 2
            k_near = int(np.argmin(d2))
            s_now = float(arc[k_near])
            s_total = float(arc[-1])
            s_rem = max(0.0, s_total - s_now)

            # Lookahead target along smooth cubic B-spline
            la_m = 0.85
            k_la = int(np.searchsorted(arc, min(s_total, s_now + la_m)))
            k_la = min(k_la, len(pts) - 1)
            sub_target = pts[k_la]

            # Further lookahead (2.4 m) for yaw pre-rotation into curves so forward +-35 deg D430
            # sweeps the inside corner of low tables from > 1.5 m away (outside 1.29 m vertical blind zone)!
            k_yaw = int(np.searchsorted(arc, min(s_total, s_now + 2.40)))
            k_yaw = min(k_yaw, len(pts) - 1)
            dy_vec = pts[k_yaw] - pos_ne
            dy_nrm = float(np.hypot(dy_vec[0], dy_vec[1]))
            if dy_nrm > 0.20:
                yaw_la_dir = dy_vec / dy_nrm

            # Curvature-aware speed limit over upcoming 1.3 m arc window (replaces 0.55 m/s flat cap!)
            k_end = int(np.searchsorted(arc, min(s_total, s_now + 1.30)))
            k_end = min(max(k_end, k_near + 1), len(kap))
            k_max = float(np.max(kap[k_near:k_end]))
            v_curv = math.sqrt(self.a_lat_max / (k_max + 1e-3))
            v_stop = math.sqrt(2.0 * float(task["accel_ms2"]) * max(0.0, s_rem))
            sp_des = min(speed_cap, v_curv, v_stop)
            d_sub = sub_target - pos_ne
            dist_sub = float(np.hypot(d_sub[0], d_sub[1]))
            u_sub = (d_sub / dist_sub) if dist_sub > 1e-5 else goal_dir
            path_dist = s_rem
        else:
            if self._detour_active:
                sub_target = np.array(self._detour_path[0], dtype=np.float64)
                if not self.use_bspline:
                    speed_cap = min(speed_cap, 0.55)
            else:
                sub_target = goal_ne
            d_sub = sub_target - pos_ne
            dist_sub = float(np.hypot(d_sub[0], d_sub[1]))
            u_sub = (d_sub / dist_sub) if dist_sub > 1e-5 else goal_dir
            dist_for_stop = dist_goal if (not self._detour_active or len(self._detour_path) <= 1) else max(dist_sub, 0.75)
            v_stop = math.sqrt(2.0 * float(task["accel_ms2"]) * max(0.0, dist_for_stop))
            sp_des = min(speed_cap, v_stop)
            if self._detour_active and self._detour_path:
                pn_p, pe_p = float(pos_ne[0]), float(pos_ne[1])
                path_dist = 0.0
                for wp in self._detour_path:
                    path_dist += math.hypot(float(wp[0]) - pn_p, float(wp[1]) - pe_p)
                    pn_p, pe_p = float(wp[0]), float(wp[1])
            else:
                path_dist = dist_goal

        vxy_des = u_sub * sp_des

        # ---- Yaw policy + FASTER-inspired depth-visibility-gated yaw-while-moving ----
        yr_max = math.radians(float(task["yaw_rate_deg_s"]))
        u_yaw = math.atan2(u_sub[1], u_sub[0])
        travel_yaw_err = abs(mn.wrap_pi(u_yaw - yaw))
        if self._detour_active or task["yaw_policy"] == "face_target":
            if dist_goal > 0.25:
                if yaw_la_dir is not None and travel_yaw_err <= math.radians(28.0):
                    # Pre-rotate freely into upcoming bends (2.4 m B-spline lookahead) so D430
                    # sweeps the inside corner of low tables BEFORE the 1.29 m vertical blind zone!
                    tgt_yaw = math.atan2(yaw_la_dir[1], yaw_la_dir[0])
                else:
                    tgt_yaw = u_yaw
            else:
                tgt_yaw = yaw
        elif task["yaw_policy"] == "fixed":
            tgt_yaw = mn.wrap_pi(math.radians(float(task["yaw_deg"])))
        else:
            tgt_yaw = self._hold_target[3]

        yr_des, yaw_err = self._yaw_rate_cmd(yaw, tgt_yaw, yr_max)

        if (self._detour_active or task["yaw_policy"] == "face_target") and dist_goal > 0.35:
            if self.use_fast_yaw:
                # FASTER known-free + D430 +-35 deg FOV geometry:
                # To keep the ENTIRE 0.95 m safety corridor (+-15 deg shoulder @ 1.5 m) inside the
                # +-35 deg D430 depth cone (catching 0.65 m low tables BEFORE the 1.29 m vertical
                # blind zone!), allow full speed up to |travel_yaw_err| <= 20 deg, continuous
                # yaw-while-moving when corridor is already depth_seen, smooth taper 20..34 deg,
                # and stop-to-rotate only above 34 deg into unseen blind corners!
                if travel_yaw_err <= math.radians(20.0):
                    self.phase = "detour" if self._detour_active else "goto"
                elif self._corridor_depth_seen(pos_ne, u_sub, look_m=1.80):
                    # FASTER known-free guarantee: corridor already swept by 3D depth -> fly while rotating!
                    scale = max(0.70, math.cos(0.5 * travel_yaw_err))
                    vxy_des = vxy_des * scale
                    self.phase = "detour" if self._detour_active else "goto"
                elif travel_yaw_err <= math.radians(32.0):
                    # Taper speed smoothly while sweeping D430 across the inside shoulder
                    frac = (math.radians(32.0) - travel_yaw_err) / math.radians(12.0)
                    vxy_des = vxy_des * (0.30 + 0.55 * frac)
                    self.phase = "detour" if self._detour_active else "goto"
                else:
                    vxy_des = np.zeros(2, dtype=np.float64)
                    self.phase = "yaw_align"
            else:
                if abs(yaw_err) > math.radians(float(self.cfg.yaw_before_move_deg)):
                    vxy_des = np.zeros(2, dtype=np.float64)
                    self.phase = "yaw_align"
                else:
                    self.phase = "detour" if self._detour_active else "goto"
        else:
            self.phase = "detour" if self._detour_active else "goto"

        # ---- Unified CBF-QP (+ ORCA dynamic half-planes) OR legacy reactive guard ----
        if self.cbf is not None:
            orca_lines = ()
            if self.orca is not None and self._dyn_obs_now:
                v_curr = obs.get("vel_ned", (0.0, 0.0, 0.0))
                orca_lines = self.orca.build_lines(
                    pos_ne, (float(v_curr[0]), float(v_curr[1])), self._dyn_obs_now, v_nom_ne=vxy_des
                )
            # Raise temporary evasive speed cap slightly when ORCA must sidestep a 1.2 m/s walker
            eff_vmax = max(speed_cap, 1.00) if orca_lines else speed_cap
            # DepthObstacleMemory is already fused into raw_bins -> O(1) low-table blind-zone safety
            vxy_safe, emerg_brake, unk_block, _ = self.cbf.filter_vel_ned(
                vxy_des, yaw, raw_bins, eff_vmax,
                extra_lines=orca_lines,
                mask_bins=self._dyn_bin_mask,
            )
            if orca_lines and math.hypot(float(vxy_safe[0] - vxy_des[0]), float(vxy_safe[1] - vxy_des[1])) > 0.05:
                self.phase = "orca_avoid"
        else:
            vxy_safe, emerg_brake, unk_block = self._apply_reactive_guard(pos_ne, yaw, raw_bins, vxy_des, speed_cap)

        if unk_block:
            if self._unknown_since is None:
                self._unknown_since = t
            elif (t - self._unknown_since) >= float(self.cfg.unknown_inspect_s):
                return self._abort_action(
                    task, "unknown obstacle sector persisted > %.1f s" % self.cfg.unknown_inspect_s,
                    events, obs)
        else:
            self._unknown_since = None

        # Deadlock monitor (exact INT-BUG-07 semantics from mission_nav.py:1661-1715)
        steady_detour_turn = False
        if self.phase == "yaw_align" and not emerg_brake and self._detour_active:
            max_turn_s = math.pi / max(yr_max, 0.15) + 1.5
            err_abs = abs(yaw_err)
            if (self._yaw_align_t0 is None or self._yaw_align_tgt is None
                    or abs(mn.wrap_pi(tgt_yaw - self._yaw_align_tgt)) > math.radians(25.0)):
                if self._yaw_align_t0 is None:
                    self._yaw_align_t0 = t
                self._yaw_align_tgt = tgt_yaw
                self._yaw_align_best_err = err_abs
                self._yaw_align_prog_t = None
            else:
                if err_abs < self._yaw_align_best_err - 0.025:
                    self._yaw_align_best_err = err_abs
                    self._yaw_align_prog_t = t
                if ((t - self._yaw_align_t0) <= max_turn_s
                        and self._yaw_align_prog_t is not None
                        and (t - self._yaw_align_prog_t) <= 0.45):
                    steady_detour_turn = True
        else:
            self._yaw_align_t0 = None
            self._yaw_align_tgt = None
            self._yaw_align_best_err = None
            self._yaw_align_prog_t = None

        win = float(self.cfg.deadlock_window_s)
        if self.phase == "yaw_align" and not self._detour_active and not emerg_brake:
            self._progress_hist = [(t, dist_goal, path_dist, float(pos_ne[0]), float(pos_ne[1]))]
        elif steady_detour_turn or self._dyn_obs_now:
            if self._progress_hist:
                self._progress_hist = [(e[0] + dt, e[1], e[2], e[3], e[4]) for e in self._progress_hist]
            else:
                self._progress_hist = [(t, dist_goal, path_dist, float(pos_ne[0]), float(pos_ne[1]))]
        else:
            self._progress_hist.append((t, dist_goal, path_dist, float(pos_ne[0]), float(pos_ne[1])))
            while len(self._progress_hist) > 2 and (t - self._progress_hist[0][0]) > win:
                self._progress_hist.pop(0)
            if len(self._progress_hist) >= 4 and (t - self._progress_hist[0][0]) >= win * 0.95:
                h0 = self._progress_hist[0]
                euc_prog = h0[1] - dist_goal
                disp_m = math.hypot(float(pos_ne[0]) - h0[3], float(pos_ne[1]) - h0[4])
                min_prog = float(self.cfg.deadlock_min_progress_m)
                peak_path = max(e[2] for e in self._progress_hist)
                path_prog = peak_path - path_dist
                detour_ok = (self._detour_active and path_prog >= min_prog and disp_m >= min_prog)
                if euc_prog < min_prog and not detour_ok and dist_goal > float(task["accept_radius_m"]) * 1.5:
                    return self._abort_action(
                        task,
                        "deadlock: progress %.2f m (path %.2f m) in %.1f s" % (euc_prog, path_prog, win),
                        events, obs)

        vd_des = self._alt_vel(h, tgt_agl, task["z_speed_ms"])
        eff_accel = max(float(task["accel_ms2"]), 1.45) if self.phase == "orca_avoid" else float(task["accel_ms2"])
        eff_jerk = max(float(task["jerk_ms3"]), 4.5) if self.phase == "orca_avoid" else float(task["jerk_ms3"])
        v_cmd, yr = self._vel_filt.step(
            [vxy_safe[0], vxy_safe[1], vd_des], yr_des, dt,
            eff_accel, eff_jerk,
            emergency_brake=emerg_brake, brake_accel=self.cfg.brake_accel_ms2,
        )

        use_pos_vel = (self.cfg.setpoint_mode == "pos_vel_ned" and not self._detour_active and not emerg_brake)
        if use_pos_vel:
            self._carrot_ne = self._carrot_ne + v_cmd[:2] * dt
            lead = self._carrot_ne - pos_ne
            lead_n = float(np.linalg.norm(lead))
            if lead_n > float(self.cfg.max_carrot_lead_m):
                self._carrot_ne = pos_ne + lead * (float(self.cfg.max_carrot_lead_m) / lead_n)
            pd_tgt = float(home["d"]) - (tgt_agl - float(home["h_ground"]))
            return self._pack_action(
                mode="pos_vel_ned",
                pn=float(self._carrot_ne[0]), pe=float(self._carrot_ne[1]), pd=pd_tgt,
                vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw=tgt_yaw, yaw_rate=yr,
                phase=self.phase, events=events, obs=obs, wp_dist_m=dist_goal,
            )

        self._carrot_ne = pos_ne.copy()
        return self._pack_action(
            mode="vel_ned", vn=v_cmd[0], ve=v_cmd[1], vd=v_cmd[2], yaw_rate=yr,
            phase=self.phase, events=events, obs=obs, wp_dist_m=dist_goal,
        )


class CbfOrcaGeneralNavController(rp.GeneralNavController):
    """RL GeneralNavController using CbfQpSafetyFilter (+ optional ORCA dynamic avoidance)."""

    def __init__(self, policy_path, goals_ned, vmax=1.0, target_h=1.05,
                 cbf_kw=None, use_orca=False, orca_mode="lidar", orca_kw=None):
        super(CbfOrcaGeneralNavController, self).__init__(
            policy_path, goals_ned, vmax=vmax, target_h=target_h, use_shield=False,
        )
        self.cbf_filter = CbfQpSafetyFilter(**(cbf_kw or {"hard_standoff": 0.92}))
        self.shield = self.cbf_filter  # drop-in compatibility for static mode!
        self.use_orca = bool(use_orca)
        self.orca_mode = str(orca_mode)
        self.orca = OrcaDynamicFilter(**(orca_kw or {})) if self.use_orca else None
        self.tracker = LidarBystanderTracker() if (self.use_orca and self.orca_mode == "lidar") else None
        self.vel_dev_hist = []

    def step_exec(self, obs):
        if not self.use_orca:
            return super(CbfOrcaGeneralNavController, self).step_exec(obs)

        # 1. Run moving-bystander tracker BEFORE GeneralNavController.step_exec so confirmed moving
        #    humans are masked out of DepthObstacleMemory (preventing 45 s ghost walls in corridors!).
        pos = obs.get("pos_ned")
        vel = obs.get("vel_ned")
        yaw = obs.get("yaw")
        bins = obs.get("bins")
        t = obs.get("t")
        if pos is None or vel is None or yaw is None or bins is None or not obs.get("fresh", True):
            return super(CbfOrcaGeneralNavController, self).step_exec(obs)

        pos_ne = np.array([float(pos[0]), float(pos[1])], dtype=np.float64)
        yaw_f = float(yaw)
        dyn_obs = []
        dyn_mask = None
        if self.orca_mode == "oracle":
            dyn_obs = list(obs.get("dynamic_obs") or ())
        elif self.tracker is not None and obs.get("bins_fresh", True):
            dyn_obs, dyn_mask = self.tracker.update(float(t), pos_ne, yaw_f, bins)

        if dyn_obs:
            _purge_dynamic_from_depth_mem(self.depth_mem, dyn_obs)
        obs_for_rl = obs
        if dyn_mask is not None and np.any(dyn_mask):
            b_static = np.asarray(bins, dtype=np.uint16).copy()
            b_static[dyn_mask] = 600
            obs_for_rl = dict(obs)
            obs_for_rl["bins"] = b_static

        # 2. Compute RL nominal velocity in NED (unshielded), then apply unified CBF-QP + ORCA in NED!
        saved_shield = self.shield
        self.shield = None
        raw_act = super(CbfOrcaGeneralNavController, self).step_exec(obs_for_rl)
        self.shield = saved_shield
        if raw_act.get("mode") != "vel_ned":
            return raw_act

        # Fuse static depth memory into live bins for CBF-QP (preserving RL-MEM-01 low-table protection)
        fused_bins = bins
        if self.depth_mem is not None and self.depth_mem.count > 0:
            mem_cm = self.depth_mem.project_bins72_cm(pos_ne[0], pos_ne[1], yaw_f)
            b_arr = np.asarray(bins, dtype=np.float64)
            live_ok = np.isfinite(b_arr) & (b_arr > 10.0) & (b_arr < 65000.0)
            fused_bins = np.minimum(np.where(live_ok, b_arr, 65535.0), mem_cm)

        v_nom = np.array([float(raw_act["vn"]), float(raw_act["ve"])], dtype=np.float64)
        orca_lines = ()
        if dyn_obs:
            orca_lines = self.orca.build_lines(
                pos_ne, (float(vel[0]), float(vel[1])), dyn_obs, v_nom_ne=v_nom
            )
        eff_vmax = max(self.vmax, 1.00) if orca_lines else self.vmax
        v_safe, _, _, active = self.cbf_filter.filter_vel_ned(
            v_nom, yaw_f, fused_bins, eff_vmax, extra_lines=orca_lines, mask_bins=dyn_mask
        )
        raw_act["vn"] = float(v_safe[0])
        raw_act["ve"] = float(v_safe[1])
        if active:
            raw_act["phase"] = "rl_orca" if orca_lines else "rl_shield"
            raw_act["meta"]["shield_active"] = True
        return raw_act


# ======================================================================
# Benchmark 0: Self-Checks (Exact QP Optimality + Python 3.6.9 AST)
# ======================================================================

def run_qp_self_check(n_trials=150):
    """Verify solve_2d_halfplane_qp against dense brute-force 2D grid optimization."""
    rng = np.random.RandomState(42)
    # Dense 2D grid inside disk of radius 1.0 m (step 0.01 m -> accuracy <= 0.007 m/s)
    g = np.linspace(-1.0, 1.0, 201)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    in_disk = (GX * GX + GY * GY) <= 1.0 + 1e-12
    px_g = GX[in_disk]
    py_g = GY[in_disk]

    max_feas_err = 0.0
    max_infeas_viol_excess = 0.0
    n_feas = 0
    n_infeas = 0

    for _ in range(n_trials):
        k_lines = int(rng.randint(1, 9))
        vmax = 1.0
        v_nom = rng.uniform(-1.3, 1.3, size=2)
        lines = []
        feas_mask = np.ones(len(px_g), dtype=np.bool_)
        for _ in range(k_lines):
            ang = float(rng.uniform(-math.pi, math.pi))
            nx, ny = math.cos(ang), math.sin(ang)
            c = float(rng.uniform(-0.8, 0.55))
            ln = make_halfplane(nx, ny, c)
            lines.append(ln)
            feas_mask &= (nx * px_g + ny * py_g >= c - 1e-9)

        vx, vy, feas = solve_2d_halfplane_qp(v_nom[0], v_nom[1], lines, vmax)
        assert math.isfinite(vx) and math.isfinite(vy)
        assert math.hypot(vx, vy) <= vmax + 1e-6

        if np.any(feas_mask):
            n_feas += 1
            # Verify QP solution satisfies all constraints
            for lpx, lpy, ldx, ldy in lines:
                assert _det2(ldx, ldy, vx - lpx, vy - lpy) >= -1e-6
            # Compare objective to brute-force grid minimum
            fx = px_g[feas_mask]
            fy = py_g[feas_mask]
            d_grid = np.min(np.hypot(fx - v_nom[0], fy - v_nom[1]))
            d_qp = math.hypot(vx - v_nom[0], vy - v_nom[1])
            # Exact continuous optimum must be <= grid optimum + grid tolerance
            err = max(0.0, d_qp - d_grid)
            if err > max_feas_err:
                max_feas_err = err
        else:
            n_infeas += 1
            # Compare maximum violation against brute-force grid minimax
            v_qp = max(-_det2(ldx, ldy, vx - lpx, vy - lpy) for lpx, lpy, ldx, ldy in lines)
            v_grid = np.zeros(len(px_g), dtype=np.float64)
            for lpx, lpy, ldx, ldy in lines:
                v_grid = np.maximum(v_grid, -_det2(ldx, ldy, px_g - lpx, py_g - lpy))
            best_grid = float(np.min(v_grid))
            excess = max(0.0, v_qp - best_grid)
            if excess > max_infeas_viol_excess:
                max_infeas_viol_excess = excess

    # Also verify Python 3.6.9 AST compatibility of this file itself
    src = Path(__file__).read_text(encoding="utf-8")
    ast.parse(src, filename=str(__file__), feature_version=(3, 6))

    return {
        "n_trials": n_trials,
        "n_feasible": n_feas,
        "n_infeasible": n_infeas,
        "max_feas_obj_excess_ms": round(float(max_feas_err), 6),
        "max_infeas_minimax_excess_ms": round(float(max_infeas_viol_excess), 6),
        "py36_ast_ok": True,
        "passed": bool(max_feas_err < 0.015 and max_infeas_viol_excess < 0.015),
    }


# ======================================================================
# Benchmark 1 & 2: Offline 2.5D Suite (rl_px4_sitl_bench.py --offline)
# ======================================================================

def run_offline_episode_custom(ctrl_name, ctrl_factory, sc, seed=0):
    """Run exact rl_px4_sitl_bench.py --offline 20 Hz closed-loop episode with a custom controller."""
    rng = np.random.RandomState(1000 + int(seed) * 31)
    dt = 0.05
    boxes = sc["boxes"]
    drift_vec = np.asarray(sc["drift_ned"], dtype=float)
    yaw_bias = float(sc["yaw_bias_rad"])
    final_goal = np.asarray(sc["goals_ned"][-1][:2], dtype=float)
    timeout_s = float(sc["timeout_s"])

    p = np.array([0.0, 0.0], dtype=float)
    vel = np.zeros(4, dtype=float)
    yaw = 0.0
    h = rlb.TARGET_H
    tau_v = 0.22

    tr = oe.MockTransport()
    ex_cfg = oe.ExecConfig(
        dry_run=False,
        require_vio=True,
        require_obs=True,
        require_battery=True,
        require_rc=True,
        require_cmd_ack=True,
        geofence_radius_m=float(sc["geofence_r"]),
        max_xy_vel_ms=1.00,
    )
    ex = oe.OffboardExecutive(config=ex_cfg, transport=tr)

    bins = rlb.synth_obstacle_bins72(p, yaw, h, boxes, rng)
    for t_init, armed, h_i in ((0.0, False, rlb.H_GROUND), (0.1, True, rlb.H_GROUND), (1.0, True, rlb.TARGET_H)):
        ex.update_status(t_init, oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL, False, True)
        ex.update_land_detected(t_init, landed=(not armed), ground_contact=(not armed))
        ex.update_local_position(
            t_init, 0.0, 0.0, -(h_i - rlb.H_GROUND), 0.0, 0.0, 0.0, 0.0,
            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
            dist_bottom=h_i, dist_bottom_valid=True,
        )
        ex.update_rc(t_init, 0.0, 0.0, 0.0, 0.0, valid=True, sticks_moving=False)
        ex.update_battery(t_init, voltage_v=16.0, remaining=0.80, cell_count=4, connected=True, warning=0)
        ex.update_vio(t_init, quality=95, lag_ms=25.0, source="lidar")
        ex.update_obstacles(t_init, bins)

    ctrl = ctrl_factory(sc)
    ok, msg = ex.start_mission(1.0, ctrl)
    if not ok:
        raise RuntimeError("start_mission failed (%s/%s): %s" % (ctrl_name, sc["name"], msg))

    nav_state = oe.NAV_POSCTL
    active_t0 = None
    nearest_clr = rlb.clearance_m(p, boxes)
    contacts = 0
    path_len = 0.0
    step_ms = []
    shield_ticks = 0
    active_ticks = 0
    yaw_align_ticks = 0
    done_ok = False
    end_reason = "timeout"
    prev_vxy = np.zeros(2, dtype=float)
    accel_sq_sum = 0.0

    max_steps = int(math.ceil((timeout_s + 5.0) / dt))
    t = 1.0
    for k in range(1, max_steps + 1):
        t = 1.0 + k * dt
        t_fly = (t - active_t0) if active_t0 is not None else 0.0
        drift_frac = min(1.0, max(0.0, t_fly / 20.0))
        est_ne = p + drift_vec * drift_frac
        est_yaw = oe.wrap_pi(yaw + yaw_bias * drift_frac)
        est_d = -(h - rlb.H_GROUND)

        if k % 2 == 0:
            bins = rlb.synth_obstacle_bins72(p, yaw, h, boxes, rng)

        ex.update_status(t, oe.ARMING_STATE_ARMED, nav_state, False, True)
        ex.update_land_detected(t, landed=False, ground_contact=False)
        ex.update_local_position(
            t, est_ne[0], est_ne[1], est_d, vel[0], vel[1], vel[2], est_yaw,
            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
            dist_bottom=h, dist_bottom_valid=True,
        )
        ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, sticks_moving=False)
        ex.update_battery(t, voltage_v=15.8, remaining=0.78, cell_count=4, connected=True, warning=0)
        ex.update_vio(t, quality=95, lag_ms=25.0, source="lidar")
        ex.update_obstacles(t, bins)

        n_cmd_before = len(tr.commands)
        n_sp_before = len(tr.setpoints)

        tic = time.perf_counter()
        ex.step(t)
        step_ms.append((time.perf_counter() - tic) * 1000.0)

        for cmd in tr.commands[n_cmd_before:]:
            if cmd["command"] == oe.CMD_DO_SET_MODE and cmd["params"][:2] == (1.0, 6.0):
                ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                nav_state = oe.NAV_OFFBOARD

        if ex.state == oe.STATE_ACTIVE_MISSION and active_t0 is None:
            active_t0 = t

        if active_t0 is not None and ex.state == oe.STATE_ACTIVE_MISSION:
            active_ticks += 1
            act = ex._last_mission_action or {}
            meta = act.get("meta") or {}
            if meta.get("shield_active") or act.get("phase") == "rl_shield":
                shield_ticks += 1
            if act.get("phase") == "yaw_align":
                yaw_align_ticks += 1

        if ex.state == oe.STATE_HOLDING and active_t0 is not None:
            act = ex._last_mission_action or {}
            if act.get("done"):
                done_ok = True
                end_reason = act.get("reason") or "goals_complete"
            else:
                end_reason = ex.last_reason or "holding"
            break
        if ex.state in (oe.STATE_FAULT, oe.STATE_CANCELLED, oe.STATE_PREFLIGHT_FAIL):
            end_reason = ex.last_reason or ex.state
            break

        if len(tr.setpoints) > n_sp_before and active_t0 is not None:
            sp = tr.setpoints[-1]
            v_sp = sp["vel_ned"] or (0.0, 0.0, 0.0)
            yr = float(sp["yawspeed"] or 0.0)
            cmd_v = np.array([v_sp[0], v_sp[1], v_sp[2], yr], dtype=float)
            vel += (dt / tau_v) * (cmd_v - vel)
            a_xy = (vel[:2] - prev_vxy) / dt
            accel_sq_sum += float(a_xy[0] ** 2 + a_xy[1] ** 2)
            prev_vxy = vel[:2].copy()
            dp = dt * (vel[:2] + rng.normal(0.0, 0.004, 2))
            p = p + dp
            path_len += float(np.linalg.norm(dp))
            yaw = oe.wrap_pi(yaw + dt * vel[3])
            h = max(rlb.H_GROUND, h - vel[2] * dt)

        clr = rlb.clearance_m(p, boxes)
        nearest_clr = min(nearest_clr, clr)
        if clr <= 0.0:
            contacts += 1
            end_reason = "contact"
            break
        if active_t0 is not None and (t - active_t0) >= timeout_s:
            end_reason = "timeout"
            break

    drift_frac_end = min(1.0, max(0.0, ((t - active_t0) if active_t0 is not None else 0.0) / 20.0))
    est_ne_end = p + drift_vec * drift_frac_end
    true_goal_err = float(np.linalg.norm(p - final_goal))
    est_goal_err = float(np.linalg.norm(est_ne_end - final_goal))
    elapsed_s = (t - active_t0) if active_t0 is not None else 0.0
    drift_norm = float(np.linalg.norm(drift_vec))
    passed = bool(done_ok and contacts == 0 and est_goal_err <= 0.55 and true_goal_err <= (0.55 + drift_norm))
    rms_acc = math.sqrt(accel_sq_sum / max(active_ticks, 1))

    return {
        "controller": ctrl_name,
        "scenario": sc["name"],
        "seed": int(seed),
        "passed": passed,
        "done": bool(done_ok),
        "contacts": int(contacts),
        "min_clearance_m": round(float(nearest_clr), 4),
        "elapsed_s": round(float(elapsed_s), 2),
        "path_len_m": round(float(path_len), 3),
        "rms_acc_ms2": round(float(rms_acc), 3),
        "shield_pct": round(100.0 * shield_ticks / max(active_ticks, 1), 1),
        "yaw_align_pct": round(100.0 * yaw_align_ticks / max(active_ticks, 1), 1),
        "cpu_med_ms": round(float(np.median(step_ms)), 3) if step_ms else 0.0,
        "cpu_p99_ms": round(float(np.percentile(step_ms, 99)), 3) if step_ms else 0.0,
        "reason": end_reason,
    }


def _make_mission_dict(sc, vmax=0.85):
    return {
        "id": "bench_" + sc["name"],
        "name": sc["description"],
        "frame": "home_ned",
        "defaults": {
            "speed_ms": min(0.85, float(vmax)),
            "accel_ms2": 0.90,
            "yaw_rate_deg_s": 20.0,
            "accept_radius_m": 0.30,
            "timeout_s": float(sc["timeout_s"]),
            "abort_policy": "hold",
        },
        "geofence": {"radius_m": float(sc["geofence_r"]), "min_agl_m": 0.30, "max_agl_m": 2.5},
        "tasks": [{"type": "goto", "n": float(g[0]), "e": float(g[1]), "agl": rlb.TARGET_H} for g in sc["goals_ned"]],
    }


def summarize_rows(rows):
    by_c = {}
    for r in rows:
        by_c.setdefault(r["controller"], []).append(r)
    out = {}
    for c, rs in by_c.items():
        n = len(rs)
        p_n = sum(1 for r in rs if r["passed"])
        cnt = sum(int(r["contacts"]) for r in rs)
        pass_t = [r["elapsed_s"] for r in rs if r["passed"]]
        all_t = [r["elapsed_s"] for r in rs]
        cpu_m = float(np.median([r["cpu_med_ms"] for r in rs]))
        out[c] = {
            "episodes": n,
            "passed": p_n,
            "pass_pct": round(100.0 * p_n / max(n, 1), 1),
            "contacts": cnt,
            "worst_clr_m": round(float(min(r["min_clearance_m"] for r in rs)), 4),
            "med_clr_m": round(float(np.median([r["min_clearance_m"] for r in rs])), 4),
            "med_time_s": round(float(np.median(pass_t if pass_t else all_t)), 2),
            "mean_time_s": round(float(np.mean(pass_t if pass_t else all_t)), 2),
            "med_path_m": round(float(np.median([r["path_len_m"] for r in rs])), 2),
            "med_rms_acc_ms2": round(float(np.median([r["rms_acc_ms2"] for r in rs])), 3),
            "med_yaw_align_pct": round(float(np.median([r["yaw_align_pct"] for r in rs])), 1),
            "cpu_med_ms": round(cpu_m, 3),
            "cpu_p99_ms": round(float(max(r["cpu_p99_ms"] for r in rs)), 3),
            "nano_core_pct": round(cpu_m * NANO_CPU_SCALE * 20.0 / 10.0, 2),  # 20 Hz -> ms * 2% = % of 1 core
        }
    return out


# ======================================================================
# Benchmark 2b: scripts/mission_test.py 10-Case Kinematic Regression Suite
# ======================================================================

def run_mission_test_ab(nav_factory, nav_label, reps=2):
    """Run all 10 scripts/mission_test.py closed-loop scenarios with a given MissionNav class."""
    ray = pad_rays(640)
    art = cv2.imread(str(ROOT / "sim/rth/pad_A3.png"), 0)
    assert art is not None, "missing sim/rth/pad_A3.png"
    rows = []

    for case in mt.CASES:
        for rep in range(reps):
            mission, obs_boxes, cfg_ov, pl_ov, drift_vec = mt.scenario_spec(case)
            rng = np.random.RandomState(101 + rep * 17)
            dt = 0.05
            angles = np.radians(np.arange(360))
            p = np.array([0.0, 0.0], dtype=float)
            vel = np.zeros(4, dtype=float)
            yaw = 0.0
            h = 0.196
            h_ground = 0.196
            nav_state = oe.NAV_POSCTL
            armed = False
            ekf_jump = np.zeros(2, dtype=float)

            tr = oe.MockTransport()
            cfg_kw = {"dry_run": False}
            cfg_kw.update(cfg_ov)
            ex = oe.OffboardExecutive(config=oe.ExecConfig(**cfg_kw), transport=tr)
            hook_calls = []

            def _hook(task, obs, _calls=hook_calls):
                _calls.append({"action": task["action_name"]})
                return "ok"

            nav_ctrl = nav_factory(mission, mn.PlannerConfig(**pl_ov), _hook)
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
            max_geofence_r = 0.0
            vio_degraded_cap_ok = True
            pilot_cancel_latency_s = None
            pilot_extra_sp = 0
            pilot_injected_t = None
            ekf_reset_held = False
            cpu_ms = []
            detour_seen = False
            t = 0.0

            for k in range(3600):
                t = k * dt
                clr = mt.clearance_m(p, obs_boxes)
                nearest_clr = min(nearest_clr, clr)
                if clr <= 0.0:
                    contacts += 1

                if t < 0.2:
                    armed = False
                    nav_state = oe.NAV_POSCTL
                elif t < 3.5:
                    armed = True
                    nav_state = oe.NAV_POSCTL
                    cmd_climb = np.array([0.0, 0.0, np.clip(h - 1.05, -0.50, 0.20), 0.0])
                    vel += (dt / 0.20) * (cmd_climb - vel)
                    h = max(h_ground, h - vel[2] * dt)
                    if h >= 1.0 and home_map is None:
                        r0 = mt.ray_scan(p, yaw, obs_boxes[obs_boxes[:, 4] > h + 0.07], angles)
                        home_map = mt.HomeMap(mt.scan_cloud(r0, angles))
                else:
                    armed = True

                drift_frac = min(1.0, max(0.0, (t - 10.0) / 30.0))
                est_ne = p + drift_vec * drift_frac + ekf_jump
                est_d = -(h - h_ground)

                if k % 4 == 0:
                    r_lid = mt.ray_scan(p, yaw, obs_boxes[obs_boxes[:, 4] > h + 0.07], angles)
                    r_lid = np.where(r_lid < 8.0, np.maximum(0.16, r_lid + rng.normal(0.0, 0.005, len(r_lid))), 8.0)
                    lid = obs_lidar_bins(r_lid, 0.0, -math.pi / 180.0, 0.0, 0.0, h)
                    depth = np.full(72, 65535, dtype=np.int64)
                    cone = np.arange(-8, 9)
                    depth_obs = obs_boxes[obs_boxes[:, 4] > 0.25]
                    depth[cone] = (mt.ray_scan(p, yaw, depth_obs, np.radians(cone * 5.0)) * 100.0).astype(np.int64)
                    bins = obs_merge(lid, depth)
                    if home_map is not None:
                        mapped = home_map.offset(mt.scan_cloud(r_lid, angles), est_ne, yaw)
                    if ex.state == oe.STATE_ACTIVE_RTH:
                        r_act = ex._last_rth_action or {}
                        if r_act.get("phase") in ("acquire", "descend") and not r_act.get("fallback"):
                            R = rotation(0.0, 0.0, yaw)
                            img = pad_render(art, ray, h, R, -p)
                            fix = det.update(img, h, R, t)

                v_cell = 4.02 - 0.001 * t
                bat_rem = 0.78
                vio_q = 95
                vio_src = "lidar"
                sticks = (0.0, 0.0, 0.0, 0.0)
                sticks_moving = False

                if case == "low_bat_auto_rth" and mission_started_t is not None and (t - mission_started_t) >= 8.0:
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
                        vio_q = 20
                        vio_src = "none"
                    elif 9.0 <= dt_m < 14.5:
                        vio_q = 0
                        vio_src = "none"
                if case == "geofence_clamp" and mission_started_t is not None and (t - mission_started_t) >= 10.0 and rth_started_t is None:
                    if p[0] >= 3.8:
                        p[0] += 0.07

                ex.update_status(t, oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED, nav_state, False, True)
                ex.update_land_detected(t, landed=(h <= h_ground + 0.02 and not armed), ground_contact=(h <= h_ground + 0.05))
                ex.update_local_position(
                    t, est_ne[0], est_ne[1], est_d, vel[0], vel[1], vel[2], yaw,
                    xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
                    dist_bottom=h, dist_bottom_valid=True,
                )
                ex.update_rc(t, sticks[0], sticks[1], sticks[2], sticks[3], valid=True, sticks_moving=sticks_moving)
                ex.update_battery(t, voltage_v=v_cell * 4.0, remaining=bat_rem, cell_count=4, connected=True, warning=0)
                ex.update_vio(t, quality=vio_q, lag_ms=25.0, source=vio_src)
                ex.update_obstacles(t, bins)
                ex.update_rth_perception(mapped=mapped, pad_fix=fix, overhead_clear=True)

                if abs(t - 3.5) < 1e-6:
                    ok, msg = ex.start_mission(t, nav_ctrl)
                    assert ok, "mission_test %s failed start: %s" % (case, msg)

                n_cmd_before = len(tr.commands)
                n_sp_before = len(tr.setpoints)
                tic = time.perf_counter()
                st = ex.step(t)
                cpu_ms.append((time.perf_counter() - tic) * 1000.0)

                if st["mission"]["detour_active"]:
                    detour_seen = True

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

                if pilot_injected_t is not None:
                    if ex.state == oe.STATE_CANCELLED and pilot_cancel_latency_s is None:
                        pilot_cancel_latency_s = t - pilot_injected_t
                    if len(tr.setpoints) > n_sp_before:
                        pilot_extra_sp += (len(tr.setpoints) - n_sp_before)
                    if (t - pilot_injected_t) >= 1.5:
                        break
                if case == "vio_ekf_degrade" and mission_started_t is not None:
                    dt_m = t - mission_started_t
                    if 4.5 <= dt_m < 6.4 and len(tr.setpoints) > n_sp_before:
                        sp_v = tr.setpoints[-1]["vel_ned"]
                        if sp_v is not None and math.hypot(sp_v[0], sp_v[1]) > 0.36:
                            vio_degraded_cap_ok = False
                    if ex.state == oe.STATE_HOLDING and dt_m >= 12.5:
                        ekf_reset_held = True
                        break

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
                            pn, pe, pd = sp["pos_ned"]
                            ff = sp["vel_ned"] if sp["vel_ned"] is not None else (0.0, 0.0, 0.0)
                            v_n = np.clip(0.8 * (pn - est_ne[0]) + ff[0], -1.0, 1.0)
                            v_e = np.clip(0.8 * (pe - est_ne[1]) + ff[1], -1.0, 1.0)
                            v_d = np.clip(1.5 * (pd - est_d) + ff[2], -0.7, 0.6)
                            yr = np.clip(1.6 * oe.wrap_pi(sp["yaw"] - yaw), -0.35, 0.35) if (
                                sp["yaw"] is not None and math.isfinite(sp["yaw"])
                            ) else float(sp["yawspeed"] or 0.0)
                            cmd_v = np.array([v_n, v_e, v_d, yr], dtype=float)
                        else:
                            v_sp = sp["vel_ned"] or (0.0, 0.0, 0.0)
                            yr = float(sp["yawspeed"] or 0.0)
                            cmd_v = np.array([v_sp[0], v_sp[1], v_sp[2], yr], dtype=float)
                        vel += (dt / 0.20) * (cmd_v - vel)
                        p += dt * (vel[:2] + rng.normal(0.0, 0.005, 2))
                        yaw = oe.wrap_pi(yaw + dt * vel[3])
                        h = max(h_ground, h - vel[2] * dt)
                        max_geofence_r = max(max_geofence_r, float(np.linalg.norm(p)))

            land_err = float(np.linalg.norm(p)) if landed else None
            ok_case = False
            if case in ("patrol_rth", "pos_vel_mode"):
                ok_case = (landed and contacts == 0 and nearest_clr >= 0.45 and land_err is not None and land_err < 0.08)
            elif case in ("obstacle_detour", "obstacle_slalom_table"):
                ok_case = (landed and detour_seen and contacts == 0 and nearest_clr >= 0.45 and land_err is not None and land_err < 0.08)
            elif case == "inspect_deliver":
                ok_case = (landed and len(hook_calls) == 1 and contacts == 0 and nearest_clr >= 0.45 and land_err is not None and land_err < 0.08)
            elif case == "low_bat_auto_rth":
                ok_case = (landed and rth_started_t is not None and contacts == 0 and nearest_clr >= 0.45 and land_err is not None and land_err < 0.08)
            elif case == "pilot_takeover":
                ok_case = (ex.state == oe.STATE_CANCELLED and pilot_cancel_latency_s is not None
                           and pilot_cancel_latency_s <= 0.051 and pilot_extra_sp == 0 and contacts == 0)
            elif case == "vio_ekf_degrade":
                ok_case = (vio_degraded_cap_ok and ekf_reset_held and contacts == 0)
            elif case == "geofence_clamp":
                ok_case = (landed and rth_started_t is not None and contacts == 0 and nearest_clr >= 0.45)
            elif case == "deadlock_abort":
                ok_case = (landed and rth_started_t is not None and contacts == 0 and nearest_clr >= 0.45 and land_err is not None and land_err < 0.08)

            rows.append({
                "nav": nav_label,
                "case": case,
                "rep": rep,
                "passed": bool(ok_case),
                "contacts": int(contacts),
                "clearance_m": round(float(nearest_clr), 4),
                "elapsed_s": round(float(t - (mission_started_t or 3.5)), 2),
                "cpu_med_ms": round(float(np.median(cpu_ms)), 3) if cpu_ms else 0.0,
                "cpu_p95_ms": round(float(np.percentile(cpu_ms, 95)), 3) if cpu_ms else 0.0,
                "land_err_m": round(land_err, 4) if land_err is not None else None,
            })
    return rows


# ======================================================================
# Benchmark 3: Moving-Bystander (1.2 m/s) Dynamic Avoidance Suite
# ======================================================================

def _ray_circles(xy, yaw, circles, angles_cw, rmax=8.0):
    """Exact analytic 2D ray-circle intersection for cylindrical moving bystanders."""
    out = np.full(len(angles_cw), rmax, dtype=float)
    if not circles:
        return out
    ux = np.cos(yaw + angles_cw)
    uy = np.sin(yaw + angles_cw)
    for ob in circles:
        rx = float(ob["pn"]) - float(xy[0])
        ry = float(ob["pe"]) - float(xy[1])
        br = float(ob["r"])
        r2 = rx * rx + ry * ry
        proj = rx * ux + ry * uy
        perp2 = r2 - proj * proj
        hit = (proj > 0.0) & (perp2 < br * br)
        if np.any(hit):
            t_hit = np.maximum(0.15, proj[hit] - np.sqrt(np.maximum(0.0, br * br - perp2[hit])))
            out[hit] = np.minimum(out[hit], t_hit)
    return out


def synth_dynamic_bins72(xy, yaw, h, boxes, dyn_obs, rng):
    """Synthesize 72x5 deg body-FRD obstacle_px4 cm bins including moving 1.75 m tall humans."""
    ang360 = np.radians(np.arange(360, dtype=float))
    lid_obs = boxes[boxes[:, 4] > h + 0.07]
    r_lid = rlb.ray_scan(xy, yaw, lid_obs, ang360, rmax=8.0)
    r_lid = np.minimum(r_lid, _ray_circles(xy, yaw, dyn_obs, ang360, rmax=8.0))
    r_lid = np.where(r_lid < 7.99, np.maximum(0.16, r_lid + rng.normal(0.0, 0.005, len(r_lid))), 8.0)
    lid = obs_lidar_bins(r_lid, 0.0, -math.pi / 180.0, 0.0, 0.0, h)

    depth = np.full(72, 65535, dtype=np.int64)
    cone = np.arange(-7, 8)
    cone_rad = np.radians(cone * 5.0)
    r_dep = rlb.ray_scan(xy, yaw, boxes[boxes[:, 4] > 0.25], cone_rad, rmax=6.0)
    r_dep = np.minimum(r_dep, _ray_circles(xy, yaw, dyn_obs, cone_rad, rmax=6.0))
    r_dep = np.where(r_dep < 5.99, np.clip(r_dep + rng.normal(0.0, 0.0077 * np.minimum(r_dep, 6.0) ** 2), 0.20, 5.99), 6.01)
    depth[cone % 72] = np.round(r_dep * 100.0).astype(np.int64)
    return obs_merge(lid, depth)


def get_dynamic_scenarios():
    """Four 1.2 m/s walking-bystander collision scenarios (non-cooperative humans!)."""
    # Bystander spec: {"id", "p0": (n,e), "v": (vn,ve), "r": 0.30, "t_start": 0.0, "bounce_box": (n0,n1,e0,e1)}
    return [
        {
            "name": "dyn_crossing_perp",
            "description": "Perpendicular 1.2 m/s bystander intercepting drone at midpoint",
            "bounds": (-2.4, 9.4, -5.0, 5.0),
            "boxes": np.asarray(rlb._wall_boxes(-2.4, 9.4, -5.0, 5.0), dtype=float),
            "goals_ned": [(6.8, 0.0, rp.FINAL)],
            "bystanders": [
                {"id": 1, "p0": (3.4, -4.4), "v": (0.0, 1.20), "r": 0.30},
            ],
            "timeout_s": 35.0,
            "geofence_r": 12.0,
        },
        {
            "name": "dyn_headon_corridor",
            "description": "3.8 m wide corridor with 1.2 m/s head-on walking bystander",
            "bounds": (-2.4, 9.6, -1.9, 1.9),
            "boxes": np.asarray(rlb._wall_boxes(-2.4, 9.6, -1.9, 1.9), dtype=float),
            "goals_ned": [(7.0, 0.0, rp.FINAL)],
            "bystanders": [
                {"id": 1, "p0": (6.8, 0.05), "v": (-1.20, 0.0), "r": 0.30},
            ],
            "timeout_s": 35.0,
            "geofence_r": 12.0,
        },
        {
            "name": "dyn_oblique_cluttered",
            "description": "2 static pillars + diagonal 1.2 m/s bystander cutting across gap",
            "bounds": (-2.4, 9.6, -4.8, 4.8),
            "boxes": np.asarray(rlb._wall_boxes(-2.4, 9.6, -4.8, 4.8) + [
                [2.8, -1.8, 0.28, 0.28, 2.4],
                [5.0, 1.9, 0.28, 0.28, 2.4],
            ], dtype=float),
            "goals_ned": [(7.0, 0.0, rp.FINAL)],
            "bystanders": [
                {"id": 1, "p0": (6.4, -3.4), "v": (-0.85, 0.85), "r": 0.30},
            ],
            "timeout_s": 40.0,
            "geofence_r": 12.0,
        },
        {
            "name": "dyn_two_crossfire",
            "description": "Two opposite 1.2 m/s bystanders + static pillar crossfire",
            "bounds": (-2.4, 9.8, -5.0, 5.0),
            "boxes": np.asarray(rlb._wall_boxes(-2.4, 9.8, -5.0, 5.0) + [
                [4.0, 2.2, 0.28, 0.28, 2.4],
            ], dtype=float),
            "goals_ned": [(7.2, 0.0, rp.FINAL)],
            "bystanders": [
                {"id": 1, "p0": (2.7, -3.5), "v": (0.0, 1.20), "r": 0.30},
                {"id": 2, "p0": (5.2, 4.4), "v": (-0.25, -1.17), "r": 0.30},
            ],
            "timeout_s": 40.0,
            "geofence_r": 12.0,
        },
    ]


def _step_bystanders(byst_specs, t_fly, bounds, seed_jitter):
    """Deterministic non-cooperative walking bystanders with wall bounce."""
    n_min, n_max, e_min, e_max = bounds
    out = []
    for j, sp in enumerate(byst_specs):
        p0 = np.array(sp["p0"], dtype=float) + seed_jitter[j]
        v = np.array(sp["v"], dtype=float)
        r = float(sp["r"])
        # Advance linearly with clean reflection at inner room walls
        pos = p0.copy()
        vel = v.copy()
        rem = max(0.0, float(t_fly))
        step = 0.05
        n_it = int(rem / step)
        frac = rem - n_it * step
        for _ in range(n_it):
            pos += vel * step
            if pos[0] < n_min + r + 0.15 or pos[0] > n_max - r - 0.15:
                vel[0] = -vel[0]
                pos[0] = np.clip(pos[0], n_min + r + 0.15, n_max - r - 0.15)
            if pos[1] < e_min + r + 0.15 or pos[1] > e_max - r - 0.15:
                vel[1] = -vel[1]
                pos[1] = np.clip(pos[1], e_min + r + 0.15, e_max - r - 0.15)
        pos += vel * frac
        out.append({"id": sp["id"], "pn": float(pos[0]), "pe": float(pos[1]),
                    "vn": float(vel[0]), "ve": float(vel[1]), "r": r})
    return out


def run_dynamic_episode(ctrl_name, ctrl_factory, sc, seed=0):
    """Run one 20 Hz closed-loop episode with 1.2 m/s non-cooperative moving bystanders."""
    rng = np.random.RandomState(2000 + int(seed) * 43)
    dt = 0.05
    boxes = sc["boxes"]
    bounds = sc["bounds"]
    final_goal = np.asarray(sc["goals_ned"][-1][:2], dtype=float)
    timeout_s = float(sc["timeout_s"])

    # Small seed-based phase jitter (+-0.25 m along path) so all 3 seeds test slightly different intercepts
    seed_jitter = [np.array([rng.uniform(-0.20, 0.20), rng.uniform(-0.25, 0.25)]) for _ in sc["bystanders"]]

    p = np.array([0.0, 0.0], dtype=float)
    vel = np.zeros(4, dtype=float)
    yaw = 0.0
    h = rlb.TARGET_H
    tau_v = 0.22

    tr = oe.MockTransport()
    ex = oe.OffboardExecutive(
        config=oe.ExecConfig(
            dry_run=False, require_vio=True, require_obs=True,
            require_battery=True, require_rc=True, require_cmd_ack=True,
            geofence_radius_m=float(sc["geofence_r"]), max_xy_vel_ms=1.05,
        ),
        transport=tr,
    )
    dyn_now = _step_bystanders(sc["bystanders"], 0.0, bounds, seed_jitter)
    bins = synth_dynamic_bins72(p, yaw, h, boxes, dyn_now, rng)
    for t_init, armed, h_i in ((0.0, False, rlb.H_GROUND), (0.1, True, rlb.H_GROUND), (1.0, True, rlb.TARGET_H)):
        ex.update_status(t_init, oe.ARMING_STATE_ARMED if armed else oe.ARMING_STATE_DISARMED, oe.NAV_POSCTL, False, True)
        ex.update_land_detected(t_init, landed=(not armed), ground_contact=(not armed))
        ex.update_local_position(
            t_init, 0.0, 0.0, -(h_i - rlb.H_GROUND), 0.0, 0.0, 0.0, 0.0,
            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
            dist_bottom=h_i, dist_bottom_valid=True,
        )
        ex.update_rc(t_init, 0.0, 0.0, 0.0, 0.0, valid=True, sticks_moving=False)
        ex.update_battery(t_init, voltage_v=16.0, remaining=0.80, cell_count=4, connected=True, warning=0)
        ex.update_vio(t_init, quality=95, lag_ms=25.0, source="lidar")
        ex.update_obstacles(t_init, bins)

    ctrl = ctrl_factory(sc)
    # Hook to pass oracle dynamic_obs cleanly only to controllers that opt into oracle mode
    orig_step_exec = ctrl.step_exec
    dyn_box = [dyn_now]

    def _wrapped_step_exec(obs):
        obs_d = dict(obs)
        obs_d["dynamic_obs"] = dyn_box[0]
        return orig_step_exec(obs_d)

    ctrl.step_exec = _wrapped_step_exec
    ok, msg = ex.start_mission(1.0, ctrl)
    if not ok:
        raise RuntimeError("start_mission failed (%s/%s): %s" % (ctrl_name, sc["name"], msg))

    nav_state = oe.NAV_POSCTL
    active_t0 = None
    nearest_static_clr = rlb.clearance_m(p, boxes)
    nearest_dyn_clr = 99.0
    contacts = 0
    dyn_contacts = 0
    static_contacts = 0
    step_ms = []
    done_ok = False
    end_reason = "timeout"

    max_steps = int(math.ceil((timeout_s + 5.0) / dt))
    t = 1.0
    for k in range(1, max_steps + 1):
        t = 1.0 + k * dt
        t_fly = (t - active_t0) if active_t0 is not None else 0.0
        dyn_now = _step_bystanders(sc["bystanders"], t_fly, bounds, seed_jitter)
        dyn_box[0] = dyn_now
        if k % 2 == 0:
            bins = synth_dynamic_bins72(p, yaw, h, boxes, dyn_now, rng)

        ex.update_status(t, oe.ARMING_STATE_ARMED, nav_state, False, True)
        ex.update_land_detected(t, landed=False, ground_contact=False)
        ex.update_local_position(
            t, p[0], p[1], -(h - rlb.H_GROUND), vel[0], vel[1], vel[2], yaw,
            xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
            dist_bottom=h, dist_bottom_valid=True,
        )
        ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, valid=True, sticks_moving=False)
        ex.update_battery(t, voltage_v=15.8, remaining=0.78, cell_count=4, connected=True, warning=0)
        ex.update_vio(t, quality=95, lag_ms=25.0, source="lidar")
        ex.update_obstacles(t, bins)

        n_cmd_before = len(tr.commands)
        n_sp_before = len(tr.setpoints)

        tic = time.perf_counter()
        ex.step(t)
        step_ms.append((time.perf_counter() - tic) * 1000.0)

        for cmd in tr.commands[n_cmd_before:]:
            if cmd["command"] == oe.CMD_DO_SET_MODE and cmd["params"][:2] == (1.0, 6.0):
                ex.update_command_ack(t, oe.CMD_DO_SET_MODE, oe.CMD_RESULT_ACCEPTED)
                nav_state = oe.NAV_OFFBOARD

        if ex.state == oe.STATE_ACTIVE_MISSION and active_t0 is None:
            active_t0 = t

        if ex.state == oe.STATE_HOLDING and active_t0 is not None:
            act = ex._last_mission_action or {}
            if act.get("done"):
                done_ok = True
                end_reason = "goals_complete"
            else:
                end_reason = ex.last_reason or "holding"
            break
        if ex.state in (oe.STATE_FAULT, oe.STATE_CANCELLED, oe.STATE_PREFLIGHT_FAIL):
            end_reason = ex.last_reason or ex.state
            break

        if len(tr.setpoints) > n_sp_before and active_t0 is not None:
            sp = tr.setpoints[-1]
            v_sp = sp["vel_ned"] or (0.0, 0.0, 0.0)
            yr = float(sp["yawspeed"] or 0.0)
            cmd_v = np.array([v_sp[0], v_sp[1], v_sp[2], yr], dtype=float)
            vel += (dt / tau_v) * (cmd_v - vel)
            p = p + dt * (vel[:2] + rng.normal(0.0, 0.004, 2))
            yaw = oe.wrap_pi(yaw + dt * vel[3])
            h = max(rlb.H_GROUND, h - vel[2] * dt)

        s_clr = rlb.clearance_m(p, boxes)
        d_clr = min(math.hypot(p[0] - ob["pn"], p[1] - ob["pe"]) - (rlb.RADIUS + ob["r"]) for ob in dyn_now)
        nearest_static_clr = min(nearest_static_clr, s_clr)
        nearest_dyn_clr = min(nearest_dyn_clr, d_clr)
        if s_clr <= 0.0:
            contacts += 1
            static_contacts += 1
            end_reason = "static_contact"
            break
        if d_clr <= 0.0:
            contacts += 1
            dyn_contacts += 1
            end_reason = "bystander_contact"
            break
        if active_t0 is not None and (t - active_t0) >= timeout_s:
            end_reason = "timeout"
            break

    goal_err = float(np.linalg.norm(p - final_goal))
    elapsed_s = (t - active_t0) if active_t0 is not None else 0.0
    min_clr = min(nearest_static_clr, nearest_dyn_clr)
    passed = bool(done_ok and contacts == 0 and goal_err <= 0.55)
    return {
        "controller": ctrl_name,
        "scenario": sc["name"],
        "seed": int(seed),
        "passed": passed,
        "contacts": int(contacts),
        "dyn_contacts": int(dyn_contacts),
        "static_contacts": int(static_contacts),
        "min_clearance_m": round(float(min_clr), 4),
        "min_dyn_clr_m": round(float(nearest_dyn_clr), 4),
        "elapsed_s": round(float(elapsed_s), 2),
        "path_len_m": 0.0,
        "rms_acc_ms2": 0.0,
        "yaw_align_pct": 0.0,
        "cpu_med_ms": round(float(np.median(step_ms)), 3) if step_ms else 0.0,
        "cpu_p99_ms": round(float(np.percentile(step_ms, 99)), 3) if step_ms else 0.0,
        "reason": end_reason,
    }


# ======================================================================
# Benchmark 4: Micro-Latency Breakdown & Jetson Nano 7.0x Budget
# ======================================================================

def run_micro_benchmarks(n_iters=400):
    rng = np.random.RandomState(7)
    # 1. solve_2d_halfplane_qp (16 constraints)
    lines16 = [make_halfplane(math.cos(a), math.sin(a), -0.3) for a in np.linspace(-math.pi, math.pi, 16, endpoint=False)]
    t_qp = []
    for _ in range(n_iters):
        vx, vy = float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))
        t0 = time.perf_counter()
        solve_2d_halfplane_qp(vx, vy, lines16, 0.85, num_fixed_lines=16)
        t_qp.append((time.perf_counter() - t0) * 1000.0)

    # 2. CbfQpSafetyFilter.filter_vel (RL 32+32 bins) vs rp.SafetyShield.filter_vel
    cbf = CbfQpSafetyFilter(hard_standoff=0.92)
    sh = rp.SafetyShield(hard_standoff=0.92)
    db = rng.uniform(0.95, 4.5, size=rp.N_DEPTH).astype(np.float32)
    lb = rng.uniform(1.05, 6.0, size=rp.N_LIDAR).astype(np.float32)
    vh = np.array([0.80, 0.25], dtype=np.float32)
    t_cbf_flu, t_sh_flu = [], []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        cbf.filter_vel(vh, db, lb, vmax=0.85)
        t_cbf_flu.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        sh.filter_vel(vh, db, lb, vmax=0.85)
        t_sh_flu.append((time.perf_counter() - t0) * 1000.0)

    # 3. CbfQpSafetyFilter.filter_vel_ned (72 bins + 2 ORCA lines)
    bins72 = np.full(OBS_NB, 450, dtype=np.uint16)
    bins72[:12] = 115
    bins72[18:26] = 135
    orca = OrcaDynamicFilter()
    dyn3 = [
        {"id": 1, "pn": 2.4, "pe": 0.4, "vn": -0.9, "ve": 0.7, "r": 0.30},
        {"id": 2, "pn": 1.8, "pe": -1.1, "vn": 0.2, "ve": 1.15, "r": 0.30},
        {"id": 3, "pn": 3.2, "pe": 0.9, "vn": -1.1, "ve": -0.4, "r": 0.30},
    ]
    t_orca, t_cbf_ned = [], []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        ol = orca.build_lines((0.0, 0.0), (0.6, 0.1), dyn3, v_nom_ne=(0.8, 0.0))
        t_orca.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        cbf.filter_vel_ned((0.8, 0.1), 0.0, bins72, 0.85, extra_lines=ol)
        t_cbf_ned.append((time.perf_counter() - t0) * 1000.0)

    # 4. LidarBystanderTracker.update (72 bins)
    trk = LidarBystanderTracker()
    t_trk = []
    for i in range(n_iters):
        t0 = time.perf_counter()
        trk.update(i * 0.10, (0.0, 0.0), 0.0, bins72)
        t_trk.append((time.perf_counter() - t0) * 1000.0)

    # 5. EgoBsplineOptimizer.optimize (10-control-point detour around U-trap)
    grid = mn.LocalOccupancyGrid(mn.PlannerConfig(), origin_ne=(0.0, 0.0))
    sc_u = rlb.get_scenario("u_trap_detour")
    b_u = rlb.synth_obstacle_bins72(np.array([0.0, 0.0]), 0.0, 1.05, sc_u["boxes"], rng)
    grid.update_from_bins((0.0, 0.0), 0.0, b_u)
    plan_u = grid.plan_astar((0.0, 0.0), (6.8, 0.0)) or [(1.0, -2.2), (4.5, -2.2), (6.8, 0.0)]
    opt = EgoBsplineOptimizer()
    t_bsp = []
    for _ in range(min(n_iters, 200)):
        t0 = time.perf_counter()
        opt.optimize((0.0, 0.0), plan_u, grid)
        t_bsp.append((time.perf_counter() - t0) * 1000.0)

    def _stat(arr, hz):
        med = float(np.median(arr))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        return {
            "med_ms": round(med, 4),
            "p95_ms": round(p95, 4),
            "p99_ms": round(p99, 4),
            "hz": hz,
            "nano_med_ms": round(med * NANO_CPU_SCALE, 3),
            "nano_core_pct": round(med * NANO_CPU_SCALE * hz / 10.0, 2),
        }

    return {
        "solve_2d_halfplane_qp_16lines": _stat(t_qp, 20),
        "SafetyShield_filter_vel_prod": _stat(t_sh_flu, 20),
        "CbfQpSafetyFilter_filter_vel_RL": _stat(t_cbf_flu, 20),
        "CbfQpSafetyFilter_filter_vel_ned_plus_ORCA": _stat(t_cbf_ned, 20),
        "OrcaDynamicFilter_build_lines_3obs": _stat(t_orca, 20),
        "LidarBystanderTracker_update_10hz": _stat(t_trk, 10),
        "EgoBsplineOptimizer_optimize_2hz": _stat(t_bsp, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=2, help="Seeds per static scenario (default 2 -> 12 eps)")
    ap.add_argument("--dyn-reps", type=int, default=3, help="Seeds per dynamic bystander scenario (default 3 -> 12 eps)")
    ap.add_argument("--skip-mission-test", action="store_true", help="Skip 10-case mission_test.py A/B")
    ap.add_argument("--json-out", type=str, default="", help="Optional JSON summary output path")
    args = ap.parse_args()
    cv2.setNumThreads(1)

    t_all = time.perf_counter()
    report = {}

    # 0. Self-checks
    sc_res = run_qp_self_check(150)
    report["self_check"] = sc_res
    print("=== 0. SELF-CHECK (2D Half-Plane QP Optimality + Python 3.6.9 AST) ===")
    print("  passed=%s trials=%d (feas=%d infeas=%d) max_feas_err=%.5f m/s max_infeas_err=%.5f m/s py36_ast=%s" % (
        sc_res["passed"], sc_res["n_trials"], sc_res["n_feasible"], sc_res["n_infeasible"],
        sc_res["max_feas_obj_excess_ms"], sc_res["max_infeas_minimax_excess_ms"], sc_res["py36_ast_ok"]), flush=True)
    assert sc_res["passed"], "QP self-check failed!"

    scenarios = [rlb.get_scenario(nm) for nm in rlb.SCENARIO_NAMES]

    # 1. RL SafetyShield vs CBF-QP A/B (12 episodes each)
    print("\n=== 1. RL SAFETY FILTER A/B (rl_px4_sitl_bench --offline, %d scenarios x %d reps = %d eps) ===" % (
        len(scenarios), args.reps, len(scenarios) * args.reps), flush=True)
    rl_specs = [
        ("baseline_90m", str(ROOT / "rl/general_nav_policy.npz")),
        ("run_v4_400m", str(ROOT / "rl/runs/2026-12-17_colab_rd/run_v4/rd_nav_policy.npz")),
    ]
    bench1_rows = []
    for pname, ppath in rl_specs:
        if not os.path.isfile(ppath):
            continue
        for variant, factory in (
            ("%s_shield92" % pname, lambda sc, p=ppath: rp.GeneralNavController(
                p, sc["goals_ned"], vmax=0.85, target_h=rlb.TARGET_H,
                use_shield=True, shield_kw={"hard_standoff": 0.92})),
            ("%s_cbfqp92" % pname, lambda sc, p=ppath: CbfOrcaGeneralNavController(
                p, sc["goals_ned"], vmax=0.85, target_h=rlb.TARGET_H,
                cbf_kw={"hard_standoff": 0.92, "gamma": 1.15, "brake_accel": 1.25, "obs_delay_s": 0.22})),
        ):
            for sc in scenarios:
                for seed in range(args.reps):
                    bench1_rows.append(run_offline_episode_custom(variant, factory, sc, seed=seed))
    b1_sum = summarize_rows(bench1_rows)
    report["bench1_rl_shield_vs_cbf"] = {"summary": b1_sum, "episodes": bench1_rows}
    for nm, s in b1_sum.items():
        print("  %-24s pass=%2d/%2d (%5.1f%%) contacts=%d worst_clr=%.3fm med_clr=%.3fm med_t=%.2fs path=%.2fm acc=%.3f cpu=%.3fms (Nano %.2f%%)" % (
            nm, s["passed"], s["episodes"], s["pass_pct"], s["contacts"], s["worst_clr_m"],
            s["med_clr_m"], s["med_time_s"], s["med_path_m"], s["med_rms_acc_ms2"], s["cpu_med_ms"], s["nano_core_pct"]), flush=True)

    # 2a. MissionNav A* vs EGO B-Spline + CBF-QP A/B on rl_px4_sitl_bench (12 episodes each)
    print("\n=== 2a. MISSION PLANNER A/B (rl_px4_sitl_bench --offline, %d eps each) ===" % (
        len(scenarios) * args.reps), flush=True)
    bench2_rows = []
    planner_variants = [
        ("mission_astar_prod", lambda sc: mn.MissionNav(_make_mission_dict(sc, 0.85))),
        ("mission_astar_cbf_only", lambda sc: EgoBsplineMissionNav(
            _make_mission_dict(sc, 0.85), use_bspline=False, use_cbf=True, use_fast_yaw=False)),
        ("ego_bspline_cbf", lambda sc: EgoBsplineMissionNav(
            _make_mission_dict(sc, 0.85), use_bspline=True, use_cbf=True, use_fast_yaw=True)),
    ]
    for nm, factory in planner_variants:
        for sc in scenarios:
            for seed in range(args.reps):
                bench2_rows.append(run_offline_episode_custom(nm, factory, sc, seed=seed))
    b2_sum = summarize_rows(bench2_rows)
    report["bench2a_mission_offline_ab"] = {"summary": b2_sum, "episodes": bench2_rows}
    for nm, s in b2_sum.items():
        print("  %-24s pass=%2d/%2d (%5.1f%%) contacts=%d worst_clr=%.3fm med_t=%.2fs mean_t=%.2fs yaw_wait=%4.1f%% cpu=%.3fms (Nano %.2f%%)" % (
            nm, s["passed"], s["episodes"], s["pass_pct"], s["contacts"], s["worst_clr_m"],
            s["med_time_s"], s["mean_time_s"], s["med_yaw_align_pct"], s["cpu_med_ms"], s["nano_core_pct"]), flush=True)
    # Per-scenario time comparison (prod vs ego_bspline_cbf)
    print("  Per-scenario median flight time (mission_astar_prod -> ego_bspline_cbf):")
    for sc in scenarios:
        sn = sc["name"]
        t_prod = float(np.median([r["elapsed_s"] for r in bench2_rows if r["controller"] == "mission_astar_prod" and r["scenario"] == sn]))
        t_ego = float(np.median([r["elapsed_s"] for r in bench2_rows if r["controller"] == "ego_bspline_cbf" and r["scenario"] == sn]))
        c_ego = min(r["min_clearance_m"] for r in bench2_rows if r["controller"] == "ego_bspline_cbf" and r["scenario"] == sn)
        p_ego = sum(1 for r in bench2_rows if r["controller"] == "ego_bspline_cbf" and r["scenario"] == sn and r["passed"])
        print("    %-22s  %.2fs -> %.2fs (%+.1f%%)  pass=%d/%d  min_clr=%.3fm" % (
            sn, t_prod, t_ego, 100.0 * (t_ego - t_prod) / max(t_prod, 0.01), p_ego, args.reps, c_ego), flush=True)

    # 2b. scripts/mission_test.py 10-case kinematic A/B
    if not args.skip_mission_test:
        print("\n=== 2b. MISSION_TEST.PY 10-CASE KINEMATIC SUITE A/B (%d reps = %d eps each) ===" % (
            args.reps, 10 * args.reps), flush=True)
        mt_prod = run_mission_test_ab(
            lambda m, pc, hk: mn.MissionNav(m, planner_cfg=pc, payload_hook=hk),
            "mission_astar_prod", reps=args.reps,
        )
        mt_ego = run_mission_test_ab(
            lambda m, pc, hk: EgoBsplineMissionNav(m, planner_cfg=pc, payload_hook=hk,
                                                  use_bspline=True, use_cbf=True, use_fast_yaw=True),
            "ego_bspline_cbf", reps=args.reps,
        )
        report["bench2b_mission_test_ab"] = {"prod": mt_prod, "ego": mt_ego}
        for lbl, rs in (("mission_astar_prod", mt_prod), ("ego_bspline_cbf", mt_ego)):
            p_n = sum(1 for r in rs if r["passed"])
            cnt = sum(r["contacts"] for r in rs)
            w_clr = min(r["clearance_m"] for r in rs)
            med_t = float(np.median([r["elapsed_s"] for r in rs]))
            cpu_m = float(np.median([r["cpu_med_ms"] for r in rs]))
            print("  %-24s pass=%2d/%2d contacts=%d worst_clr=%.3fm med_t=%.2fs cpu=%.3fms (Nano %.2f%%)" % (
                lbl, p_n, len(rs), cnt, w_clr, med_t, cpu_m, cpu_m * NANO_CPU_SCALE * 2.0), flush=True)
        for case in mt.CASES:
            rp_c = [r for r in mt_prod if r["case"] == case]
            re_c = [r for r in mt_ego if r["case"] == case]
            print("    %-22s  prod=%d/%d (%.1fs, clr=%.3fm)  ego=%d/%d (%.1fs, clr=%.3fm)" % (
                case,
                sum(r["passed"] for r in rp_c), len(rp_c), float(np.median([r["elapsed_s"] for r in rp_c])),
                min(r["clearance_m"] for r in rp_c),
                sum(r["passed"] for r in re_c), len(re_c), float(np.median([r["elapsed_s"] for r in re_c])),
                min(r["clearance_m"] for r in re_c),
            ), flush=True)

    # 3. Dynamic Moving-Bystander (1.2 m/s) Stress Suite
    dyn_scenarios = get_dynamic_scenarios()
    print("\n=== 3. MOVING-BYSTANDER (1.2 m/s) DYNAMIC AVOIDANCE A/B (%d scenarios x %d seeds = %d eps) ===" % (
        len(dyn_scenarios), args.dyn_reps, len(dyn_scenarios) * args.dyn_reps), flush=True)
    base_pol = str(ROOT / "rl/general_nav_policy.npz")
    dyn_variants = [
        ("mission_astar_prod", lambda sc: mn.MissionNav(_make_mission_dict(sc, 0.85))),
        ("baseline_90m_shield92", lambda sc: rp.GeneralNavController(
            base_pol, sc["goals_ned"], vmax=0.85, target_h=rlb.TARGET_H,
            use_shield=True, shield_kw={"hard_standoff": 0.92})),
        ("baseline_90m_cbf_static", lambda sc: CbfOrcaGeneralNavController(
            base_pol, sc["goals_ned"], vmax=0.85, target_h=rlb.TARGET_H, use_orca=False)),
        ("baseline_90m_cbf_orca_lidar", lambda sc: CbfOrcaGeneralNavController(
            base_pol, sc["goals_ned"], vmax=0.85, target_h=rlb.TARGET_H,
            use_orca=True, orca_mode="lidar")),
        ("ego_cbf_orca_oracle", lambda sc: EgoBsplineMissionNav(
            _make_mission_dict(sc, 0.85), use_bspline=True, use_cbf=True, use_fast_yaw=True,
            use_orca=True, orca_mode="oracle")),
        ("ego_cbf_orca_lidar", lambda sc: EgoBsplineMissionNav(
            _make_mission_dict(sc, 0.85), use_bspline=True, use_cbf=True, use_fast_yaw=True,
            use_orca=True, orca_mode="lidar")),
    ]
    bench3_rows = []
    for nm, factory in dyn_variants:
        for sc in dyn_scenarios:
            for seed in range(args.dyn_reps):
                bench3_rows.append(run_dynamic_episode(nm, factory, sc, seed=seed))
    b3_sum = summarize_rows(bench3_rows)
    # Add dynamic-contact breakdown
    for nm in b3_sum:
        rs = [r for r in bench3_rows if r["controller"] == nm]
        b3_sum[nm]["dyn_contacts"] = sum(r["dyn_contacts"] for r in rs)
        b3_sum[nm]["static_contacts"] = sum(r["static_contacts"] for r in rs)
        b3_sum[nm]["worst_dyn_clr_m"] = round(float(min(r["min_dyn_clr_m"] for r in rs)), 4)
    report["bench3_dynamic_bystanders"] = {"summary": b3_sum, "episodes": bench3_rows}
    for nm, s in b3_sum.items():
        print("  %-28s pass=%2d/%2d (%5.1f%%) coll=%d (dyn=%d sta=%d) worst_clr=%.3fm (dyn=%.3fm) med_t=%.2fs cpu=%.3fms" % (
            nm, s["passed"], s["episodes"], s["pass_pct"], s["contacts"], s["dyn_contacts"],
            s["static_contacts"], s["worst_clr_m"], s["worst_dyn_clr_m"], s["med_time_s"], s["cpu_med_ms"]), flush=True)

    # 4. Micro-latency & Jetson Nano 7.0x CPU budget
    print("\n=== 4. MICRO-LATENCY & PROJECTED JETSON NANO (7.0x) CPU BUDGET ===", flush=True)
    micro = run_micro_benchmarks(400)
    report["bench4_micro_cpu"] = micro
    for nm, s in micro.items():
        print("  %-44s med=%.4fms p95=%.4fms p99=%.4fms @%2dHz -> Nano %.3fms (%.2f%% core)" % (
            nm, s["med_ms"], s["p95_ms"], s["p99_ms"], s["hz"], s["nano_med_ms"], s["nano_core_pct"]), flush=True)

    report["wall_s"] = round(time.perf_counter() - t_all, 2)
    print("\nTotal benchmark wall time: %.2f s" % report["wall_s"], flush=True)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Wrote JSON summary: %s" % out_p, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
