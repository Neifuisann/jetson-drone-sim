#!/usr/bin/env python3
"""Shared pure-Python 3.6.9 + NumPy navigation, safety, and active-perception primitives.

Single source of truth imported by BOTH real/jetson/rth.py and real/jetson/mission_nav.py
(zero pymavlink, zero scipy, zero torch, zero ROS 2 imports):
  - SmoothVelocityFilter: jerk- and accel-limited 3D velocity + yaw-rate smoother with
    jerk-continuous emergency braking and zero-overshoot arrival curve.
  - make_halfplane / solve_2d_halfplane_qp: exact 2D minimum-intervention LP1/LP2/LP3 QP.
  - CbfQpSafetyFilter: braking-aware static + dynamic collision-cone (C3BF / time-varying)
    2D CBF-QP with opposing-wall midpoint yield for narrow corridors (2.10-2.38 m) and
    strict NaN/Inf fail-safe handling.
  - EgoBsplineOptimizer: vectorized ESDF-free {p, v} cubic B-spline smoother (Zhou RA-L 2021).
  - OrcaDynamicFilter: non-cooperative 2D ORCA velocity-obstacle half-planes (van den Berg 2011).
  - LidarBystanderTracker: 10 Hz 2D lidar moving-bystander tracker with yaw-aware FOV-edge
    discrimination (detects entering humans at +-40 deg while rejecting yaw-clipped static
    low-table edges), fast-closing confirmation, and dynamic trail-carving history.
  - ActivePerceptionYaw: 4-layer PAMPC / Fisher-Information active-perception yaw & speed
    scheduler over a 24x15 deg world visual-richness ring and .ir_texture.json telemetry.

Why each default is what it is:
  ir_tex_max_age_s=1.0     Matches rs_ir_pub.py .ir_texture.json staleness threshold.
  turn_branch_deg=160.0    Only override shortest-way turn direction when |err| >= 160 deg.
  tex_yaw_high=30.0        Proactively scales yaw rate down before OpenVINS n_feat collapses.
  tex_speed_high=22.0      Gently caps cruise speed over low-texture scenes (down to 0.50x).
  info_bias_max_deg=20.0   Info-gain bias toward richer side, clamped inside +-35 deg D430 cone.
  cone_safe_max_deg=35.0   Keeps D430 +-43.5 deg horizontal FOV covering the swept corridor.
  lidar_odom_yaw_cap=0.55  Caps yaw rate during lidar_odom bridge to prevent scan-match slip.
  emerg_jerk_floor=12.0    Bounds emergency-brake jerk (<= 12-15 m/s^3 vs 215 m/s^3 step snap)
                           while adding only ~0.04 m stopping distance from 0.85 m/s.
"""
import math

import numpy as np

OBS_NB = 72
OBS_INC_DEG = 5.0
OBS_UNKNOWN = 65535
_QP_EPS = 1e-9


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


def wrap_pi(a):
    return math.atan2(math.sin(a), math.cos(a))


def vec_norm(v):
    """float(np.linalg.norm(v)), the same bits, at a third of the cost for a short float64 vector (about 30 calls per RTH tick)."""
    if type(v) is np.ndarray and v.ndim == 1 and v.dtype.char == 'd':
        return math.sqrt(v.dot(v))
    return float(np.linalg.norm(v))


# ======================================================================
# Smooth Velocity & Jerk-Continuous Braking Filter
# ======================================================================

class SmoothVelocityFilter(object):
    """Accel- and jerk-limited 3D velocity + yaw-rate smoother matched to PX4 MPC limits.

    Uses a time-optimal jerk-limited arrival curve a = sqrt(2 * j * |dv|) in both normal
    and emergency-brake modes so velocity never snaps instantaneously to target and
    self.a[:2] is never teleported to zero (eliminating the ~215 m/s^3 braking jerk spike).
    """

    def __init__(self):
        self.v = np.zeros(3, dtype=np.float64)
        self.a = np.zeros(3, dtype=np.float64)
        self.yaw_rate = 0.0
        self._init = False

    def reset(self, vel_ned=None):
        if vel_ned is not None and len(vel_ned) >= 3 and _finite(vel_ned[0], vel_ned[1], vel_ned[2]):
            self.v = np.array([float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2])], dtype=np.float64)
        else:
            self.v = np.zeros(3, dtype=np.float64)
        self.a = np.zeros(3, dtype=np.float64)
        self.yaw_rate = 0.0
        self._init = True

    def step(self, v_des, yaw_rate_des, dt, accel_xy, jerk_xy, accel_z=1.0, max_yaw_acc=1.5,
             emergency_brake=False, brake_accel=1.25, emerg_jerk=None):
        if not self._init:
            self.reset()
        dt = max(0.01, min(float(dt), 0.2)) if _finite(dt) else 0.05
        try:
            vd = np.asarray(v_des, dtype=np.float64)
        except (TypeError, ValueError):
            vd = np.zeros(3, dtype=np.float64)
            emergency_brake = True
        if vd.shape != (3,) or not np.isfinite(vd).all():
            vd = np.zeros(3, dtype=np.float64)
            emergency_brake = True
        if not _finite(yaw_rate_des):
            yaw_rate_des = 0.0
        accel_xy = float(accel_xy) if (_finite(accel_xy) and float(accel_xy) > 0.05) else 0.80
        jerk_xy = float(jerk_xy) if (_finite(jerk_xy) and float(jerk_xy) > 0.05) else 2.50
        brake_accel = float(brake_accel) if (_finite(brake_accel) and float(brake_accel) > 0.05) else 1.25
        accel_z = float(accel_z) if (_finite(accel_z) and float(accel_z) > 0.05) else 1.0
        max_yaw_acc = float(max_yaw_acc) if (_finite(max_yaw_acc) and float(max_yaw_acc) > 0.05) else 1.5

        if emergency_brake:
            a_lim = brake_accel
            if emerg_jerk is not None and _finite(emerg_jerk) and float(emerg_jerk) > 0.5:
                j_lim = float(emerg_jerk)
            else:
                # High-authority yet jerk-bounded braking ramp (~0.04 m extra stop distance
                # from 0.85 m/s while cutting discrete jerk > 14x vs instant acceleration snap).
                j_lim = max(jerk_xy * 4.0, 12.0)
        else:
            a_lim = accel_xy
            j_lim = jerk_xy

        err = vd[:2] - self.v[:2]
        err_n = vec_norm(err)
        max_da = j_lim * dt

        if err_n <= 1e-4 and vec_norm(self.a[:2]) <= max_da:
            self.v[:2] = vd[:2]
            self.a[:2] = 0.0
        else:
            if err_n > 1e-6:
                # Stopping-aware acceleration magnitude: ramps smoothly to 0 as err -> 0
                a_stop = math.sqrt(2.0 * j_lim * err_n)
                a_lin = err_n / max(dt, 0.12 if emergency_brake else 0.15)
                a_mag = min(a_lim, a_stop, max(a_lin, 0.5 * a_stop))
                a_req = (err / err_n) * a_mag
            else:
                a_req = np.zeros(2, dtype=np.float64)

            da = a_req - self.a[:2]
            dan = vec_norm(da)
            if dan > max_da:
                self.a[:2] += da * (max_da / dan)
            else:
                self.a[:2] = a_req

            dv_step = self.a[:2] * dt
            dv_n = vec_norm(dv_step)
            # Prevent overshoot while keeping acceleration continuous (bounded by max_da).
            if err_n > 1e-6 and float(np.dot(dv_step, err)) > 0.0 and dv_n > err_n:
                a_exact = err / dt
                da_ex = a_exact - self.a[:2]
                da_ex_n = vec_norm(da_ex)
                if da_ex_n <= max_da * 1.05:
                    self.v[:2] = vd[:2]
                    self.a[:2] = a_exact
                else:
                    # Smoothly step along bounded jerk rather than snapping self.a[:2] -> 0
                    self.v[:2] += dv_step * (err_n / dv_n)
                    # Blend acceleration toward 0 without violating j_lim
                    a_nrm = vec_norm(self.a[:2])
                    if a_nrm > max_da:
                        self.a[:2] *= (a_nrm - max_da) / a_nrm
                    else:
                        self.a[:2] = 0.0
            else:
                self.v[:2] += dv_step

        # Vertical velocity (accel-limited)
        dz_v = float(vd[2]) - float(self.v[2])
        max_dz = accel_z * dt
        self.v[2] += max(-max_dz, min(max_dz, dz_v))

        # Yaw rate (accel-limited)
        dyr = float(yaw_rate_des) - self.yaw_rate
        max_dyr = max_yaw_acc * dt
        self.yaw_rate += max(-max_dyr, min(max_dyr, dyr))
        return self.v.copy(), float(self.yaw_rate)


# ======================================================================
# Exact 2D Half-Plane QP (van den Berg STAR 2011)
# ======================================================================

def make_halfplane(nx, ny, c):
    """Convert normalized half-plane constraint n . v >= c into RVO2 line (px, py, dx, dy).

    Feasible region lies to the LEFT of directed line p + t * d:
      det(d, v - p) = dx * (vy - py) - dy * (vx - px) = nx * vx + ny * vy - c >= 0
    with d = (ny, -nx), p = (c * nx, c * ny).
    """
    nrm = math.hypot(nx, ny)
    if nrm < _QP_EPS or not math.isfinite(nrm) or not math.isfinite(c):
        return None
    inv = 1.0 / nrm
    ux = nx * inv
    uy = ny * inv
    c_n = c * inv
    px = c_n * ux
    py = c_n * uy
    if not (math.isfinite(c_n) and math.isfinite(px) and math.isfinite(py)):
        return None
    return (px, py, uy, -ux)


def _linear_program_1(lines, line_no, radius, opt_x, opt_y, direction_opt):
    px, py, dx, dy = lines[line_no]
    dot_p = px * dx + py * dy
    disc = dot_p * dot_p + radius * radius - (px * px + py * py)
    if not math.isfinite(disc) or disc < 0.0:
        return False, 0.0, 0.0
    sqrt_disc = math.sqrt(disc)
    t_left = -dot_p - sqrt_disc
    t_right = -dot_p + sqrt_disc

    for i in range(line_no):
        ipx, ipy, idx, idy = lines[i]
        denom = dx * idy - dy * idx
        num = idx * (py - ipy) - idy * (px - ipx)
        if not (math.isfinite(denom) and math.isfinite(num)):
            return False, 0.0, 0.0
        if abs(denom) <= _QP_EPS:
            if num < -_QP_EPS:
                return False, 0.0, 0.0
            continue
        t = num / denom
        if not math.isfinite(t):
            return False, 0.0, 0.0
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

    out_x = px + t_opt * dx
    out_y = py + t_opt * dy
    if not (math.isfinite(out_x) and math.isfinite(out_y)):
        return False, 0.0, 0.0
    return True, out_x, out_y


def _linear_program_2(lines, radius, opt_x, opt_y, direction_opt):
    if direction_opt:
        rx = opt_x * radius
        ry = opt_y * radius
    else:
        n2 = opt_x * opt_x + opt_y * opt_y
        if n2 > radius * radius and n2 > _QP_EPS:
            sc = radius / math.sqrt(n2)
            rx = opt_x * sc
            ry = opt_y * sc
        else:
            rx = opt_x
            ry = opt_y

    for i in range(len(lines)):
        px, py, dx, dy = lines[i]
        det_v = dx * (ry - py) - dy * (rx - px)
        if (not math.isfinite(det_v)) or det_v < -1e-8:
            ok, nx, ny = _linear_program_1(lines, i, radius, opt_x, opt_y, direction_opt)
            if not ok:
                return i, rx, ry
            rx, ry = nx, ny
    return len(lines), rx, ry


def _linear_program_3(lines, num_obst_lines, begin_line, radius, rx, ry):
    distance = 0.0
    n_lines = len(lines)
    c_cap = radius + 1e4
    for i in range(begin_line, n_lines):
        ipx, ipy, idx, idy = lines[i]
        viol = idx * (ipy - ry) - idy * (ipx - rx)
        if math.isfinite(viol) and viol > distance + 1e-8:
            proj_lines = list(lines[:num_obst_lines])
            for j in range(num_obst_lines, i):
                jpx, jpy, jdx, jdy = lines[j]
                det_ij = idx * jdy - idy * jdx
                if abs(det_ij) <= _QP_EPS:
                    if idx * jdx + idy * jdy > 0.0:
                        continue
                    ptx = 0.5 * (ipx + jpx)
                    pty = 0.5 * (ipy + jpy)
                else:
                    t_int = (jdx * (ipy - jpy) - jdy * (ipx - jpx)) / det_ij
                    if not math.isfinite(t_int):
                        continue
                    ptx = ipx + t_int * idx
                    pty = ipy + t_int * idy
                if not (math.isfinite(ptx) and math.isfinite(pty)):
                    continue
                pdx = jdx - idx
                pdy = jdy - idy
                pn = math.hypot(pdx, pdy)
                if pn > _QP_EPS and math.isfinite(pn):
                    udx = pdx / pn
                    udy = pdy / pn
                    pc = udx * pty - udy * ptx
                    if math.isfinite(pc):
                        if pc < -c_cap:
                            pc = -c_cap
                        elif pc > c_cap:
                            pc = c_cap
                        proj_lines.append((-pc * udy, pc * udx, udx, udy))

            fail_k, cand_x, cand_y = _linear_program_2(proj_lines, radius, -idy, idx, True)
            if fail_k == len(proj_lines) and math.isfinite(cand_x) and math.isfinite(cand_y):
                rx, ry = cand_x, cand_y
            new_viol = idx * (ipy - ry) - idy * (ipx - rx)
            if math.isfinite(new_viol):
                distance = max(0.0, new_viol)
    return rx, ry


def _sanitize_qp_lines(lines, vmax, num_fixed_lines=0):
    """Validate and canonicalize half-plane lines into origin-closest form without overflow."""
    clean = []
    n_fix_in = max(0, int(num_fixed_lines))
    n_fix_out = 0
    c_min_keep = -(vmax + 1.0)
    c_max_clamp = vmax + 1e4
    _isfin = math.isfinite
    _hypot = math.hypot

    for idx, ln in enumerate(lines):
        if ln is None or len(ln) < 4:
            return [], 0, False
        try:
            px = float(ln[0])
            py = float(ln[1])
            dx = float(ln[2])
            dy = float(ln[3])
        except (TypeError, ValueError):
            return [], 0, False
        if not (_isfin(px) and _isfin(py) and _isfin(dx) and _isfin(dy)):
            return [], 0, False
        d_len = _hypot(dx, dy)
        if not _isfin(d_len) or d_len <= _QP_EPS:
            return [], 0, False
        inv_d = 1.0 / d_len
        udx = dx * inv_d
        udy = dy * inv_d
        p_scale = max(abs(px), abs(py))
        if p_scale > 1e150:
            inv_s = 1.0 / p_scale
            c_scaled = udx * (py * inv_s) - udy * (px * inv_s)
            if not _isfin(c_scaled):
                return [], 0, False
            if c_scaled < -1e-12:
                continue
            if c_scaled > 1e-12:
                c = c_max_clamp
            else:
                c = c_scaled * p_scale
                if not _isfin(c):
                    c = c_max_clamp if c_scaled >= 0.0 else c_min_keep - 1.0
        else:
            c = udx * py - udy * px
            if not _isfin(c):
                return [], 0, False
        if c < c_min_keep:
            continue
        if c > c_max_clamp:
            c = c_max_clamp
        clean.append((-c * udy, c * udx, udx, udy))
        if idx < n_fix_in:
            n_fix_out += 1
    return clean, n_fix_out, True


def solve_2d_halfplane_qp(v_nom_x, v_nom_y, lines, vmax, num_fixed_lines=0):
    """Exact 2D minimum-intervention QP over ||v|| <= vmax and half-plane lines."""
    try:
        vnx = float(v_nom_x)
        vny = float(v_nom_y)
        vm = float(vmax)
    except (TypeError, ValueError):
        return 0.0, 0.0, True
    if not (math.isfinite(vnx) and math.isfinite(vny) and math.isfinite(vm)) or vm <= 0.0:
        return 0.0, 0.0, True
    if vm > 1e6:
        vm = 1e6

    if not lines:
        nrm = math.hypot(vnx, vny)
        if nrm > vm:
            s = vm / nrm
            return vnx * s, vny * s, True
        return vnx, vny, True

    clean, clean_fixed, ok = _sanitize_qp_lines(lines, vm, num_fixed_lines=num_fixed_lines)
    if not ok:
        return 0.0, 0.0, False
    if not clean:
        nrm = math.hypot(vnx, vny)
        if nrm > vm:
            s = vm / nrm
            return vnx * s, vny * s, True
        return vnx, vny, True

    fail_line, rx, ry = _linear_program_2(clean, vm, vnx, vny, False)
    if fail_line == len(clean):
        if not (math.isfinite(rx) and math.isfinite(ry)):
            return 0.0, 0.0, False
        nrm = math.hypot(rx, ry)
        if nrm > vm + 1e-9:
            s = vm / nrm
            rx *= s
            ry *= s
        return rx, ry, True

    if fail_line < clean_fixed:
        n_fix_eff = 0
        rx, ry = _linear_program_3(clean, 0, 0, vm, 0.0, 0.0)
    else:
        n_fix_eff = max(0, min(clean_fixed, fail_line))
        rx, ry = _linear_program_3(clean, n_fix_eff, fail_line, vm, rx, ry)

    if not (math.isfinite(rx) and math.isfinite(ry)):
        return 0.0, 0.0, False

    d_star = 0.0
    for i in range(n_fix_eff, len(clean)):
        ipx, ipy, idx, idy = clean[i]
        viol = idx * (ipy - ry) - idy * (ipx - rx)
        if math.isfinite(viol) and viol > d_star:
            d_star = viol
    for eps_relax in (1e-6, 1e-4):
        d_shift = d_star + eps_relax
        relaxed = list(clean[:n_fix_eff])
        for i in range(n_fix_eff, len(clean)):
            ipx, ipy, idx, idy = clean[i]
            relaxed.append((ipx + d_shift * idy, ipy - d_shift * idx, idx, idy))
        fail_r, rx2, ry2 = _linear_program_2(relaxed, vm, vnx, vny, False)
        if fail_r == len(relaxed) and math.isfinite(rx2) and math.isfinite(ry2):
            rx, ry = rx2, ry2
            break

    if not (math.isfinite(rx) and math.isfinite(ry)):
        return 0.0, 0.0, False
    nrm = math.hypot(rx, ry)
    if nrm > vm + 1e-9:
        s = vm / nrm
        rx *= s
        ry *= s
    return rx, ry, False


# ======================================================================
# Braking-Aware Static + Dynamic Collision-Cone (C3BF) 2D CBF-QP
# ======================================================================

class CbfQpSafetyFilter(object):
    """Minimum-intervention braking-aware 2D CBF-QP filter (Ames ECC 2019; Singletary RA-L 2022).

    Adds:
      - Opposing-wall midpoint yield for narrow corridors (2.10-2.38 m with 1.20 m nominal
        standoff) so off-center drones center smoothly along the hallway without deadlock.
      - Dynamic collision-cone / time-varying CBF (C3BF) half-planes using tracked obstacle
        velocity v_obs so closing humans trigger immediate retreat/lateral yield before overlap.
      - Full NaN/Inf fail-safe handling.
      - wall_floor_m: giving way to a moving person never costs more wall distance than this. Until 2026-12-23 walls and
        person were relaxed alike, and a person crossing a 3 m corridor pushed the drone into the wall (3 of 6 simulated).
    """

    def __init__(self, hard_standoff=0.95, gamma=1.15, brake_accel=1.25, obs_delay_s=0.25,
                 gamma_rec=0.85, wall_yield_m=0.72, active_margin_m=0.85, sector_reduce_deg=10.0,
                 drone_radius_m=0.40, dyn_margin_m=0.50, wall_floor_m=0.62):
        self.wall_floor_m = float(wall_floor_m)
        self.hard_standoff = float(hard_standoff)
        self.gamma = float(gamma)
        self.brake_accel = max(0.2, float(brake_accel))
        self.obs_delay_s = max(0.0, float(obs_delay_s))
        self.gamma_rec = float(gamma_rec)
        self.wall_yield_m = float(wall_yield_m)
        self.active_margin_m = float(active_margin_m)
        self.sector_reduce_deg = float(sector_reduce_deg)
        self.drone_radius_m = float(drone_radius_m)
        self.dyn_margin_m = float(dyn_margin_m)
        ang = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)
        self._cos_frd = np.cos(ang)
        self._sin_frd = np.sin(ang)

    def _v_in_max(self, r_m, standoff):
        h = r_m - standoff
        if h > 0.0:
            a_b = self.brake_accel
            a_tau = a_b * self.obs_delay_s
            v_brk = math.sqrt(a_tau * a_tau + 2.0 * a_b * h) - a_tau
            v_lin = self.gamma * h
            return v_brk if v_brk < v_lin else v_lin
        return -self.gamma_rec * (-h)

    def _build_dynamic_cbf_lines(self, pos_ne, dynamic_obs, conflict=None):
        """Time-varying collision-cone CBF half-planes accounting for obstacle velocity v_obs."""
        if pos_ne is None or not dynamic_obs or len(pos_ne) < 2:
            return []
        if not _finite(pos_ne[0], pos_ne[1]):
            return []
        pn, pe = float(pos_ne[0]), float(pos_ne[1])
        lines = []
        for ob in dynamic_obs:
            if isinstance(ob, dict):
                bn, be = ob.get("pn"), ob.get("pe")
                bvn, bve = ob.get("vn", 0.0), ob.get("ve", 0.0)
                br = ob.get("r", 0.30)
            elif ob is not None and len(ob) >= 5:
                bn, be, bvn, bve, br = ob[0], ob[1], ob[2], ob[3], ob[4]
            else:
                continue
            if not _finite(bn, be, bvn, bve, br):
                continue
            rn = float(bn) - pn
            re = float(be) - pe
            d = math.hypot(rn, re)
            if d < 1e-4 or d > 6.5:
                continue
            ux = rn / d
            uy = re / d
            r_safe = self.drone_radius_m + max(0.05, float(br)) + self.dyn_margin_m
            # Relative velocity constraint: u . (v_drone - v_obs) <= v_in_max(d, r_safe)
            # => -u . v_drone >= -(u . v_obs + v_in_max(d, r_safe))
            v_obs_proj = ux * float(bvn) + uy * float(bve)
            if conflict is not None and d < r_safe + 1.0 and v_obs_proj < -0.20:
                conflict.append(True)
            v_lim = self._v_in_max(d, r_safe)
            c = -(v_obs_proj + v_lim)
            ln = make_halfplane(-ux, -uy, c)
            if ln is not None:
                lines.append(ln)
        return lines

    def _build_lines_from_rays(self, ux_arr, uy_arr, r_arr, vmax, standoff):
        stop_d = (vmax * vmax) / (2.0 * self.brake_accel) + vmax * self.obs_delay_s
        r_cut = standoff + max(stop_d + 0.25, self.active_margin_m)
        idx = np.flatnonzero((r_arr >= 0.0) & (r_arr < r_cut))
        if idx.size == 0:
            return []

        order = idx[np.argsort(r_arr[idx])]
        if self.sector_reduce_deg > 0.0 and idx.size > 16:
            cos_dedup = math.cos(math.radians(self.sector_reduce_deg))
            kept = []
            for k in order:
                ux = float(ux_arr[k])
                uy = float(uy_arr[k])
                rk = float(r_arr[k])
                dup = False
                for kux, kuy, kr in kept:
                    if ux * kux + uy * kuy >= cos_dedup and rk >= kr - 0.02:
                        dup = True
                        break
                if dup:
                    continue
                kept.append((ux, uy, rk))
        else:
            kept = [(float(ux_arr[k]), float(uy_arr[k]), float(r_arr[k])) for k in order]

        n_kept = len(kept)
        eff_st = [standoff] * n_kept
        enc = [i for i in range(n_kept) if kept[i][2] < standoff]
        if enc:
            # Opposing-wall midpoint yield: covers both symmetric narrow corridors
            # (both rays < standoff) and off-center narrow corridors (one ray < standoff
            # and opposite ray within standoff + 0.30 m with r_a + r_b < 2 * standoff).
            two_st = 2.0 * standoff
            for ia in enc:
                ux_a, uy_a, r_a = kept[ia]
                for ib in range(n_kept):
                    if ib == ia:
                        continue
                    ux_b, uy_b, r_b = kept[ib]
                    if r_b >= standoff + 0.30 or (r_a + r_b) >= two_st:
                        continue
                    if ux_a * ux_b + uy_a * uy_b < -0.94:
                        mid_r = max(0.55, self.drone_radius_m, standoff - 0.04, 0.5 * (r_a + r_b))
                        if mid_r < eff_st[ia]:
                            eff_st[ia] = mid_r
                        if mid_r < eff_st[ib]:
                            eff_st[ib] = mid_r

        lines = []
        for i in range(n_kept):
            ux, uy, rk = kept[i]
            ln = make_halfplane(-ux, -uy, -self._v_in_max(rk, eff_st[i]))
            if ln is not None:
                lines.append(ln)
        return lines

    def filter_vel_ned(self, v_nom_ned, yaw, bins72, vmax, extra_lines=(), mask_bins=None,
                       dynamic_obs=None, pos_ne=None):
        """Filter NED velocity against 72x5 deg bins + optional ORCA & dynamic C3BF half-planes.

        Returns (v_out_ned (2,) float64, emerg_bool, unk_block_bool, active_bool).
        """
        try:
            yaw_f = float(yaw)
        except (TypeError, ValueError):
            yaw_f = float("nan")
        if not math.isfinite(yaw_f):
            return np.zeros(2, dtype=np.float64), True, True, True

        try:
            vmax_raw = float(vmax)
        except (TypeError, ValueError):
            vmax_raw = 0.0
        vmax_f = max(0.0, vmax_raw) if math.isfinite(vmax_raw) else 0.0
        try:
            vn_raw = float(v_nom_ned[0])
            ve_raw = float(v_nom_ned[1])
        except (TypeError, ValueError, IndexError):
            vn_raw, ve_raw = 0.0, 0.0
        vn_nom = vn_raw if math.isfinite(vn_raw) else 0.0
        ve_nom = ve_raw if math.isfinite(ve_raw) else 0.0

        if bins72 is None or len(bins72) != OBS_NB:
            return np.zeros(2, dtype=np.float64), False, True, True

        b_in = np.asarray(bins72)
        if b_in.dtype.kind == "u":
            has_unk = int(b_in.max()) >= OBS_UNKNOWN
            b = b_in.astype(np.float64)
            is_unk = (b >= OBS_UNKNOWN - 0.5) if has_unk else None
        elif b_in.dtype.kind == "i":
            has_unk = (int(b_in.max()) >= OBS_UNKNOWN) or (int(b_in.min()) < 0)
            b = b_in.astype(np.float64)
            is_unk = ((b < 0.0) | (b >= OBS_UNKNOWN - 0.5)) if has_unk else None
        else:
            b = b_in.astype(np.float64, copy=False)
            fin_b = np.isfinite(b)
            is_unk_arr = (~fin_b) | (b < 0.0) | (b >= OBS_UNKNOWN - 0.5)
            has_unk = bool(np.any(is_unk_arr))
            is_unk = is_unk_arr if has_unk else None

        r_m = np.where(is_unk, np.inf, b * 0.01) if has_unk else (b * 0.01)
        if (r_m == 0).all():
            return np.zeros(2, dtype=np.float64), True, False, True

        conflict = []
        dyn_lines = self._build_dynamic_cbf_lines(pos_ne, dynamic_obs, conflict) if (dynamic_obs and pos_ne is not None) else []
        has_dyn = bool(extra_lines) or bool(dyn_lines)

        # When dynamic ORCA/C3BF lines are active in narrow halls, yield static wall standoff cleanly
        # and balance static vs dynamic constraints in LP3 (n_fix=0).
        eff_rs = min(self.hard_standoff, max(0.55, self.drone_radius_m, self.wall_yield_m)) if conflict else self.hard_standoff

        if mask_bins is not None:
            m_arr = np.asarray(mask_bins, dtype=np.bool_)
            r_m = np.where(m_arr & (r_m >= eff_rs), np.inf, r_m)

        sp_nom = math.hypot(vn_nom, ve_nom)
        near_r = float(r_m.min()) if (not has_unk or np.isfinite(r_m).any()) else 99.0
        if sp_nom <= 1e-4 and (not has_dyn) and near_r >= eff_rs and (not has_unk):
            return np.zeros(2, dtype=np.float64), False, False, False
        if sp_nom <= 1e-4 and not has_dyn and near_r < eff_rs:
            # Two nearly opposing penetration constraints can intersect only at
            # high longitudinal speed. Hold instead of accelerating out of hover.
            close = np.flatnonzero(r_m < eff_rs)
            if close.size > 1 and np.any(self._cos_frd[close[:, None] - close] < -0.94):
                return np.zeros(2, dtype=np.float64), True, False, True

        cy = math.cos(yaw_f)
        sy = math.sin(yaw_f)
        ux = cy * self._cos_frd - sy * self._sin_frd
        uy = sy * self._cos_frd + cy * self._sin_frd

        unk_block = False
        if sp_nom > 1e-4 and has_unk:
            uh_n = vn_nom / sp_nom
            uh_e = ve_nom / sp_nom
            along = ux * uh_n + uy * uh_e
            if (is_unk & (along > 0.92)).any():
                return np.zeros(2, dtype=np.float64), True, True, True

        static_lines = self._build_lines_from_rays(ux, uy, r_m, vmax_f, standoff=eff_rs)
        if has_unk:
            for k in np.flatnonzero(is_unk):
                ln_u = make_halfplane(-float(ux[k]), -float(uy[k]), 0.0)
                if ln_u is not None:
                    static_lines.append(ln_u)

        fixed = []
        if has_dyn and self.wall_floor_m > 0.0:
            r_wall = r_m if mask_bins is None else np.where(np.asarray(mask_bins, dtype=np.bool_), np.inf, r_m)
            fixed = self._build_lines_from_rays(ux, uy, r_wall, vmax_f, standoff=min(eff_rs, self.wall_floor_m))
        all_lines = fixed + static_lines
        if extra_lines:
            all_lines.extend(extra_lines)
        if dyn_lines:
            all_lines.extend(dyn_lines)

        n_fix = len(fixed) if has_dyn else len(static_lines)
        vn, ve, feasible = solve_2d_halfplane_qp(
            vn_nom, ve_nom, all_lines, vmax_f, num_fixed_lines=n_fix
        )
        emerg = bool((near_r < (eff_rs - 0.10)) or (not feasible))
        active = bool(math.hypot(vn - vn_nom, ve - ve_nom) > 1e-3)
        return np.array([vn, ve], dtype=np.float64), emerg, unk_block, active


# ======================================================================
# Vectorized EGO-Planner ESDF-Free Cubic B-Spline Optimizer
# ======================================================================

class EgoBsplineOptimizer(object):
    """Vectorized EGO-Planner ESDF-free {p, v} cubic B-spline smoother (Zhou et al. RA-L 2021)."""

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
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        arr = arr[:, :2]
        fin = np.all(np.isfinite(arr), axis=1)
        if not np.all(fin):
            arr = arr[fin]
        if len(arr) < 2:
            return arr.copy()
        diffs = np.diff(arr, axis=0)
        seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
        keep = np.concatenate([[True], np.isfinite(seg_l) & (seg_l > 1e-4)])
        arr = arr[keep]
        if len(arr) < 2:
            return arr.copy()
        diffs = np.diff(arr, axis=0)
        seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate([[0.0], np.cumsum(seg_l)])
        total = float(cum[-1])
        if (not math.isfinite(total)) or total < 1e-3:
            return arr[[0, -1]].copy()
        n_ctrl = max(4, min(22, int(math.ceil(total / self.ctrl_spacing_m)) + 1))
        s_grid = np.linspace(0.0, total, n_ctrl)
        return np.column_stack([np.interp(s_grid, cum, arr[:, 0]), np.interp(s_grid, cum, arr[:, 1])])

    def _extract_bbox_occ(self, grid, guide):
        if grid is None or len(guide) == 0 or not bool(np.all(np.isfinite(guide))):
            return None
        res = grid.res
        pad = self.safe_clearance_m + 0.60
        i0, j0 = grid.world_to_cell(float(np.min(guide[:, 0])) - pad, float(np.min(guide[:, 1])) - pad)
        i1, j1 = grid.world_to_cell(float(np.max(guide[:, 0])) + pad, float(np.max(guide[:, 1])) + pad)
        n = grid.n_cells
        i0, i1 = max(0, min(n, i0)), max(0, min(n, i1 + 1))
        j0, j1 = max(0, min(n, j0)), max(0, min(n, j1 + 1))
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
        m = len(ctrl)
        if m < 2:
            return ctrl.copy(), np.zeros(len(ctrl)), np.zeros(len(ctrl))
        if m == 2:
            d = ctrl[1] - ctrl[0]
            L = float(np.hypot(d[0], d[1]))
            if not math.isfinite(L) or L <= 1e-6:
                n_s = 2
                L = 0.0
            else:
                n_s = max(2, min(200, int(math.ceil(L / self.sample_ds_m)) + 1))
            t = np.linspace(0.0, 1.0, n_s)
            return ctrl[0][None, :] + t[:, None] * d[None, :], t * L, np.zeros(n_s, dtype=np.float64)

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
        ddB = np.column_stack([om, 3.0 * u - 2.0, -3.0 * u + 1.0, u])

        idx4 = np.arange(n_segs)[:, None] + np.arange(4)[None, :]
        P_all = cp[idx4]
        pos = np.einsum("su,nud->nsd", B, P_all).reshape(-1, 2)
        vel = np.einsum("su,nud->nsd", dB, P_all).reshape(-1, 2)
        acc = np.einsum("su,nud->nsd", ddB, P_all).reshape(-1, 2)
        cross = np.abs(vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0])
        v2 = vel[:, 0] ** 2 + vel[:, 1] ** 2
        kap_body = cross / np.power(np.maximum(v2, 1e-6), 1.5)

        pts = np.vstack([pos, ctrl[-1:]])
        kap = np.concatenate([kap_body, np.array([0.0], dtype=np.float64)])
        diffs = np.diff(pts, axis=0)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        return pts, arc, kap

    def _curve_is_clear(self, grid, pts):
        n = grid.n_cells
        bf = grid._blocked_flat
        inv_res = 1.0 / grid.res
        o0 = float(grid.origin[0]) - grid.half
        o1 = float(grid.origin[1]) - grid.half
        _floor = math.floor
        for k in range(1, len(pts) - 1):
            pn_k = float(pts[k, 0])
            pe_k = float(pts[k, 1])
            if not _finite(pn_k, pe_k):
                return False
            ci = int(_floor((pn_k - o0) * inv_res + 0.5))
            cj = int(_floor((pe_k - o1) * inv_res + 0.5))
            if 0 <= ci < n and 0 <= cj < n and bf[ci * n + cj]:
                return False
        return True

    def optimize(self, start_ne, astar_waypoints, grid):
        """Smooth A* guiding polyline into a collision-free cubic B-spline with analytic curvature."""
        poly = []
        if start_ne is not None and len(start_ne) >= 2 and _finite(start_ne[0], start_ne[1]):
            poly.append((float(start_ne[0]), float(start_ne[1])))
        if astar_waypoints is not None:
            for w in astar_waypoints:
                if w is not None and len(w) >= 2 and _finite(w[0], w[1]):
                    poly.append((float(w[0]), float(w[1])))
        if not poly:
            empty = np.zeros((0, 2), dtype=np.float64)
            z1 = np.zeros(0, dtype=np.float64)
            return {"pts": empty, "arc": z1, "kappa": z1, "ctrl": empty, "fallback": True}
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

            d2 = Q_look[2:] - 2.0 * Q_look[1:-1] + Q_look[:-2]
            grad[1:-1] += (-2.0 * ws2) * d2
            if m > 3:
                grad[1:-2] += ws2 * d2[1:]
                grad[2:-1] += ws2 * d2[:-1]

            grad[1:-1] += (2.0 * self.w_guide) * (Q_look[1:-1] - guide[1:-1])

            if obs_pts is not None and len(obs_pts) > 0:
                Qi = Q_look[1:-1]
                Gi = guide[1:-1]
                dn = Qi[:, 0:1] - obs_pts[None, :, 0]
                de = Qi[:, 1:2] - obs_pts[None, :, 1]
                d2_mat = dn * dn + de * de
                k_min = np.argmin(d2_mat, axis=1)
                d_min = np.sqrt(d2_mat[np.arange(m - 2), k_min])
                active = d_min < sf
                if np.any(active):
                    ai = np.flatnonzero(active)
                    p_ij = obs_pts[k_min[ai]]
                    q_a = Qi[ai]
                    g_a = Gi[ai]
                    d_a = d_min[ai]
                    diff_q = q_a - p_ij
                    diff_g = g_a - p_ij
                    g_nrm = np.hypot(diff_g[:, 0], diff_g[:, 1])
                    v_ij = np.where(
                        (d_a[:, None] > 1e-4),
                        diff_q / np.maximum(d_a[:, None], 1e-6),
                        diff_g / np.maximum(g_nrm[:, None], 1e-6),
                    )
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
# Non-Cooperative 2D ORCA Dynamic Velocity Obstacles
# ======================================================================

class OrcaDynamicFilter(object):
    """Non-cooperative 2D ORCA velocity-obstacle half-plane generator (van den Berg STAR 2011)."""

    def __init__(self, drone_radius=0.40, dyn_margin=0.50, time_horizon=2.8,
                 responsibility=1.0, resolve_dt=0.30, max_range_m=6.5):
        self.drone_radius = float(drone_radius)
        self.dyn_margin = float(dyn_margin)
        self.time_horizon = max(0.5, float(time_horizon))
        self.responsibility = float(responsibility)
        self.resolve_dt = max(0.10, float(resolve_dt))
        self.max_range_m = float(max_range_m)
        self._side_mem = {}

    def reset(self):
        self._side_mem.clear()

    def build_lines(self, pos_ne, vel_ne, dynamic_obs, v_nom_ne=None):
        lines = []
        pa_n = float(pos_ne[0])
        pa_e = float(pos_ne[1])
        va_n = float(vel_ne[0]) if _finite(vel_ne[0]) else 0.0
        va_e = float(vel_ne[1]) if _finite(vel_ne[1]) else 0.0
        inv_tau = 1.0 / self.time_horizon
        inv_res = 1.0 / self.resolve_dt
        active_ids = set()

        for idx, ob in enumerate(dynamic_obs):
            if isinstance(ob, dict):
                bn, be = float(ob["pn"]), float(ob["pe"])
                bvn, bve = float(ob["vn"]), float(ob["ve"])
                br = float(ob.get("r", 0.30))
                tid = ob.get("id", idx)
            else:
                bn, be, bvn, bve, br = float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3]), float(ob[4])
                tid = ob[5] if len(ob) > 5 else idx
            if not _finite(bn, be, bvn, bve, br):
                continue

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
                wn = vrel_n - inv_tau * rel_n
                we = vrel_e - inv_tau * rel_e
                w_len_sq = wn * wn + we * we
                dot_prod = wn * rel_n + we * rel_e

                if dot_prod < 0.0 and (dot_prod * dot_prod > comb_r_sq * w_len_sq):
                    w_len = math.sqrt(max(w_len_sq, _QP_EPS))
                    uwn, uwe = wn / w_len, we / w_len
                    dx, dy = uwe, -uwn
                    mag = comb_r * inv_tau - w_len
                    un, ue = mag * uwn, mag * uwe
                else:
                    leg = math.sqrt(max(0.0, dist_sq - comb_r_sq))
                    det_pw = rel_n * we - rel_e * wn
                    prev_side = self._side_mem.get(tid, 0)
                    if abs(det_pw) < 0.12 * math.sqrt(dist_sq):
                        if prev_side != 0:
                            choose_left = (prev_side > 0)
                        elif v_nom_ne is not None and _finite(v_nom_ne[0], v_nom_ne[1]):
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
                wn = vrel_n - inv_res * rel_n
                we = vrel_e - inv_res * rel_e
                w_len = math.hypot(wn, we)
                if w_len > 1e-6:
                    uwn, uwe = wn / w_len, we / w_len
                else:
                    d_now = math.hypot(rel_n, rel_e)
                    uwn, uwe = (-rel_n / d_now, -rel_e / d_now) if d_now > 1e-6 else (-1.0, 0.0)
                dx, dy = uwe, -uwn
                mag = comb_r * inv_res - w_len
                un, ue = mag * uwn, mag * uwe

            lines.append((va_n + self.responsibility * un, va_e + self.responsibility * ue, dx, dy))

        for old_id in list(self._side_mem.keys()):
            if old_id not in active_ids:
                self._side_mem.pop(old_id, None)
        return lines


# ======================================================================
# 10 Hz 2D Lidar Moving-Bystander Tracker (Yaw-Aware FOV-Edge Fix)
# ======================================================================

class LidarBystanderTracker(object):
    """Lightweight 10 Hz 2D lidar moving-bystander detector & alpha-beta tracker (< 0.05 ms).

    Upgrades vs legacy tracker:
      - Tracks clusters near the +-40 deg D430 FOV edge (bins 63-65 / 7-9) instead of dropping
        them outright, suppressing a track ONLY when it stays glued to the edge while the drone
        yaws with nearly constant body-frame range (signature of a clipped static low table).
        Real entering humans at +-40 deg are detected immediately.
      - Fast-closing confirmation: confirms at hits >= 2 when speed >= 0.90 m/s, displacement
        >= 0.11 m, aligned motion, and non-edge-clipped (~100 ms latency vs 200-300 ms).
      - Exposes dynamic trail-carving history via trail_points() so pre-confirmation ghost cells
        behind a crossing human are cleared from both rth and mission_nav occupancy maps.
    """

    def __init__(self, max_range_m=6.5, cluster_gap_m=0.52, max_width_m=1.15,
                 assoc_gate_m=0.75, alpha=0.65, beta=0.48, min_speed_ms=0.45,
                 min_hits=3, min_disp_m=0.22, max_miss_s=0.45,
                 fast_confirm_speed_ms=0.90, fast_confirm_disp_m=0.11,
                 max_confirm_speed_ms=2.15):
        self.max_range_m = float(max_range_m)
        self.cluster_gap_m = float(cluster_gap_m)
        self.max_width_m = float(max_width_m)
        self.assoc_gate_m = float(assoc_gate_m)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.min_speed_ms = float(min_speed_ms)
        self.min_hits = int(min_hits)
        self.min_disp_m = float(min_disp_m)
        self.max_miss_s = float(max_miss_s)
        self.fast_confirm_speed_ms = float(fast_confirm_speed_ms)
        self.fast_confirm_disp_m = float(fast_confirm_disp_m)
        self.max_confirm_speed_ms = float(max_confirm_speed_ms)
        ang = np.arange(OBS_NB, dtype=np.float64) * math.radians(OBS_INC_DEG)
        self._cos_b = np.cos(ang).tolist()
        self._sin_b = np.sin(ang).tolist()
        self._tracks = {}
        self._next_id = 1
        self._last_t = None
        self._last_yaw = None
        self._last_mask = None

    def reset(self):
        self._tracks.clear()
        self._next_id = 1
        self._last_t = None
        self._last_yaw = None
        self._last_mask = None

    def _cluster_scan(self, pos_ne, yaw, bins72):
        if bins72 is None or len(bins72) != OBS_NB:
            return []
        b_list = np.asarray(bins72, dtype=np.float64).tolist()
        cy = math.cos(float(yaw))
        sy = math.sin(float(yaw))
        p0_n = float(pos_ne[0])
        p0_e = float(pos_ne[1])
        max_cm = self.max_range_m * 100.0
        gap = self.cluster_gap_m
        _hypot = math.hypot
        _isfin = math.isfinite
        cos_b = self._cos_b
        sin_b = self._sin_b

        pn = [0.0] * OBS_NB
        pe = [0.0] * OBS_NB
        valid = [False] * OBS_NB
        any_v = False
        for k in range(OBS_NB):
            bv = b_list[k]
            if _isfin(bv) and 15.0 < bv < max_cm and bv < OBS_UNKNOWN - 0.5:
                rm = bv * 0.01
                ck = cos_b[k]
                sk = sin_b[k]
                pn[k] = p0_n + rm * (cy * ck - sy * sk)
                pe[k] = p0_e + rm * (sy * ck + cy * sk)
                valid[k] = True
                any_v = True
        if not any_v:
            return []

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
                if _hypot(pn[k] - pn[pk], pe[k] - pe[pk]) <= gap:
                    cur.append(k)
                else:
                    clusters.append(cur)
                    cur = [k]
        if cur:
            clusters.append(cur)

        if len(clusters) >= 2 and clusters[0][0] == 0 and clusters[-1][-1] == OBS_NB - 1:
            if _hypot(pn[0] - pn[OBS_NB - 1], pe[0] - pe[OBS_NB - 1]) <= gap:
                clusters[0] = clusters[-1] + clusters[0]
                clusters.pop()

        out = []
        for cl in clusters:
            n_cl = len(cl)
            if n_cl < 2 or n_cl > 24:
                continue
            k0, k1 = cl[0], cl[-1]
            # Tag (do NOT drop!) clusters abutting the +-35..+-43.5 deg D430 FOV edges.
            # Track-level suppression rejects pure yaw-induced edge crawl of static low tables
            # while admitting real humans entering across +-40 deg.
            edge_clipped = (k0 in (63, 64, 65)) or (k1 in (7, 8, 9))
            sn = 0.0
            se = 0.0
            min_pn = pn[cl[0]]
            max_pn = min_pn
            min_pe = pe[cl[0]]
            max_pe = min_pe
            for bk in cl:
                b_pn = pn[bk]
                b_pe = pe[bk]
                sn += b_pn
                se += b_pe
                if b_pn < min_pn:
                    min_pn = b_pn
                elif b_pn > max_pn:
                    max_pn = b_pn
                if b_pe < min_pe:
                    min_pe = b_pe
                elif b_pe > max_pe:
                    max_pe = b_pe
            # Bounding-box diagonal catches wrapped 360-deg rings whose endpoints k0, k1 are adjacent.
            width = _hypot(max_pn - min_pn, max_pe - min_pe)
            if width > self.max_width_m:
                continue
            cn_arc = sn / n_cl
            ce_arc = se / n_cl
            dn_c = cn_arc - p0_n
            de_c = ce_arc - p0_e
            d_c = _hypot(dn_c, de_c)
            r_est = max(0.24, min(0.42, 0.5 * width + 0.08))
            if d_c > 0.15:
                cn = cn_arc + (dn_c / d_c) * (0.55 * r_est)
                ce = ce_arc + (de_c / d_c) * (0.55 * r_est)
            else:
                cn, ce = cn_arc, ce_arc
            out.append({
                "pn": cn,
                "pe": ce,
                "r": r_est,
                "bins": cl,
                "edge_clipped": edge_clipped,
                "r_body": d_c,
            })
        return out

    def update(self, t, pos_ne, yaw, bins72):
        """Update tracker on a new scan; returns (confirmed_dyn_obs_list, dynamic_bin_mask_72)."""
        t_f = float(t)
        yaw_f = float(yaw)
        if not (_finite(t_f, yaw_f) and _finite(pos_ne[0], pos_ne[1])):
            return [], np.zeros(OBS_NB, dtype=np.bool_)

        if self._last_t is not None and t_f < self._last_t - 0.5:
            self.reset()
        if self._last_t is not None and abs(t_f - self._last_t) < 0.06:
            if not self._tracks:
                return [], None
            dyn = self.current_obstacles(t_f)
            return dyn, (self._last_mask if dyn else None)
        if self._last_yaw is not None and abs(wrap_pi(yaw_f - self._last_yaw)) > 0.22:
            self._tracks.clear()
            self._last_t = t_f
            self._last_yaw = yaw_f
            self._last_mask = None
            return [], None

        dt = (t_f - self._last_t) if (self._last_t is not None and 0.04 < (t_f - self._last_t) < 1.0) else 0.10
        self._last_t = t_f
        self._last_yaw = yaw_f

        meas = self._cluster_scan(pos_ne, yaw_f, bins72)
        if not meas and not self._tracks:
            self._last_mask = None
            return [], None

        preds = {}
        for tid, tr in self._tracks.items():
            preds[tid] = (tr["pn"] + tr["vn"] * dt, tr["pe"] + tr["ve"] * dt)

        used_meas = set()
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
                    tr["vn"] = (m["pn"] - tr["pn"]) / dt
                    tr["ve"] = (m["pe"] - tr["pe"]) / dt
                    tr["pn"] = m["pn"]
                    tr["pe"] = m["pe"]
                else:
                    tr["pn"] = pr_n + self.alpha * rn
                    tr["pe"] = pr_e + self.alpha * re
                    tr["vn"] = tr["vn"] + (self.beta / dt) * rn
                    tr["ve"] = tr["ve"] + (self.beta / dt) * re
                v_sp = math.hypot(tr["vn"], tr["ve"])
                if v_sp > 3.0:
                    sc = 3.0 / v_sp
                    tr["vn"] *= sc
                    tr["ve"] *= sc
                tr["r"] = 0.7 * tr["r"] + 0.3 * m["r"]
                tr["hits"] += 1
                tr["last_seen"] = t_f
                tr["bins"] = m["bins"]
                tr["edge_only"] = bool(tr.get("edge_only", False) and m["edge_clipped"])
                tr["had_edge"] = bool(tr.get("had_edge", False) or m["edge_clipped"])
                if not m["edge_clipped"]:
                    tr["clean_hits"] = int(tr.get("clean_hits", 0)) + 1
                tr["last_yaw"] = yaw_f
                tr["last_r_body"] = m["r_body"]
                hist = tr.setdefault("hist", [])
                hist.append((m["pn"], m["pe"], m["r"]))
                if len(hist) > 6:
                    del hist[0]
            else:
                tr["pn"], tr["pe"] = pr_n, pr_e
                tr["bins"] = ()

        for j, m in enumerate(meas):
            if j in used_meas:
                continue
            self._tracks[self._next_id] = {
                "id": self._next_id,
                "pn": m["pn"],
                "pe": m["pe"],
                "pn0": m["pn"],
                "pe0": m["pe"],
                "t0": t_f,
                "vn": 0.0,
                "ve": 0.0,
                "r": m["r"],
                "hits": 1,
                "last_seen": t_f,
                "bins": m["bins"],
                "edge_only": bool(m["edge_clipped"]),
                "had_edge": bool(m["edge_clipped"]),
                "clean_hits": 0 if m["edge_clipped"] else 1,
                "yaw0": yaw_f,
                "last_yaw": yaw_f,
                "r0_body": m["r_body"],
                "last_r_body": m["r_body"],
                "hist": [(m["pn"], m["pe"], m["r"])],
            }
            self._next_id += 1

        for tid in list(self._tracks.keys()):
            if (t_f - self._tracks[tid]["last_seen"]) > self.max_miss_s:
                self._tracks.pop(tid, None)

        dyn = self.current_obstacles(t_f)
        if not dyn:
            self._last_mask = None
            return [], None
        mask = np.zeros(OBS_NB, dtype=np.bool_)
        for ob in dyn:
            tr = self._tracks.get(ob["id"])
            if tr:
                for bk in tr["bins"]:
                    mask[bk] = True
                    mask[(bk - 1) % OBS_NB] = True
                    mask[(bk + 1) % OBS_NB] = True
        self._last_mask = mask
        return dyn, mask

    def current_obstacles(self, t_now):
        out = []
        min_spd = self.min_speed_ms
        min_disp = self.min_disp_m
        min_avg_spd = 0.60 * min_spd
        min_h = self.min_hits
        for tid, tr in self._tracks.items():
            hits = tr["hits"]
            if hits < min_h:
                continue
            # Suppress ONLY tracks that stayed glued to the +-40 deg D430 FOV edge while the
            # drone yawed with nearly constant body-frame range (clipped static low-table edge).
            if tr.get("edge_only", False):
                dyaw = abs(wrap_pi(float(tr.get("last_yaw", 0.0)) - float(tr.get("yaw0", 0.0))))
                dr_body = abs(float(tr.get("last_r_body", 0.0)) - float(tr.get("r0_body", 0.0)))
                if dyaw >= 0.025 and dr_body < 0.20:
                    continue
            # Wait for 3 clean hits once a track leaves the FOV edge so emerging low tables do
            # not spoof a bystander from their clipped entry frames.
            if tr.get("had_edge", False) and not tr.get("edge_only", False):
                if int(tr.get("clean_hits", 0)) < min_h:
                    continue
            dn = tr["pn"] - tr["pn0"]
            de = tr["pe"] - tr["pe0"]
            disp = math.hypot(dn, de)
            v_sp = math.hypot(tr["vn"], tr["ve"])
            age = max(0.20, float(tr["last_seen"]) - float(tr.get("t0", tr["last_seen"])))
            v_avg = disp / age
            aligned = (disp > 1e-6 and v_sp > 1e-6
                       and ((tr["vn"] * dn + tr["ve"] * de) / (v_sp * disp)) >= 0.65)
            # Require consistent speed (rejects static-corner jumps where instantaneous v >> v_avg)
            # and realistic pedestrian speed (<= max_confirm_speed_ms).
            if (aligned
                    and min_spd <= v_sp <= self.max_confirm_speed_ms
                    and disp >= min_disp
                    and v_avg >= min_avg_spd
                    and v_avg >= 0.50 * v_sp):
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

    def trail_points(self, dyn_obs=None, back_steps=(0.0, 0.25, 0.50)):
        """Return recent (pn, pe, r) circles along confirmed dynamic obstacles' paths for ghost carving."""
        pts = []
        if dyn_obs is None:
            return pts
        for ob in dyn_obs:
            if not isinstance(ob, dict):
                continue
            tid = ob.get("id")
            tr = self._tracks.get(tid)
            if tr is not None:
                hist = tr.get("hist") or ()
                for hp in hist:
                    if len(hp) >= 3 and _finite(hp[0], hp[1], hp[2]):
                        pts.append((float(hp[0]), float(hp[1]), float(hp[2])))
            pn = ob.get("pn")
            pe = ob.get("pe")
            vn = ob.get("vn", 0.0)
            ve = ob.get("ve", 0.0)
            br = ob.get("r", 0.30)
            if _finite(pn, pe, vn, ve, br):
                for bs in back_steps:
                    pts.append((float(pn) - float(bs) * float(vn),
                                float(pe) - float(bs) * float(ve),
                                max(0.24, float(br))))
        return pts


# ======================================================================
# 4-Layer Active-Perception Yaw & Speed Scheduler (PAMPC / Fisher Info)
# ======================================================================

class ActivePerceptionYaw(object):
    """4-layer active-perception yaw & speed scheduler sharing .ir_texture.json contract.

    Layers:
      L1 (Optimal Large-Turn Direction + 24x15 deg World Richness Ring):
         Maintains a lightweight 24x15 deg world-frame texture richness ring updated whenever
         obs["ir_tex"] is fresh. When |err| >= 160 deg, breaks the CW/CCW branch cut toward
         the richer hemisphere using live (R - L) + learned ring.
      L2 (Predictive Yaw-Rate & Speed Throttle):
         Computes directional richness R_turn = R (CW, yaw_rate > 0) or L (CCW, yaw_rate < 0).
         Proactively scales eff_yaw_max down toward yaw_min_scale when min(C, R_turn) < 30,
         and caps cruise speed gently (down to 0.50x) when tex < 22 before n_feat collapses.
      L3 (Bounded Info-Gain Yaw Bias inside D430 Safe Cone):
         Adds yaw_bias = clamp(k_info * (R - L)/(L + C + R + 15.0), -20 deg, +20 deg),
         clamped so |travel_bearing - yaw_cmd| <= 35 deg (keeps D430 covering swept corridor).
      L4 (Blind-Yaw Freeze):
         Immediately freezes yaw (0.00 rad/s) whenever pos_source in ("holdover", "none", "land"),
         and caps yaw_scale <= 0.55 on "lidar_odom".
    """

    N_RING = 24
    RING_STEP_RAD = math.radians(15.0)
    BLIND_SOURCES = ("holdover", "none", "land")

    def __init__(self, yaw_q_high=75.0, yaw_q_low=50.0, yaw_feat_high=9.0, yaw_feat_low=6.0,
                 yaw_min_scale=0.35, lidar_odom_yaw_cap=0.55, ir_tex_max_age_s=1.0,
                 tex_yaw_high=30.0, tex_yaw_low=8.0, tex_speed_high=22.0, tex_speed_low=6.0,
                 speed_min_scale=0.50, k_info_deg=35.0, max_bias_deg=20.0, max_cone_deg=35.0,
                 turn_branch_deg=160.0, ring_ema_alpha=0.25):
        self.yaw_q_high = float(yaw_q_high)
        self.yaw_q_low = float(yaw_q_low)
        self.yaw_feat_high = float(yaw_feat_high)
        self.yaw_feat_low = float(yaw_feat_low)
        self.yaw_min_scale = float(yaw_min_scale)
        self.lidar_odom_yaw_cap = float(lidar_odom_yaw_cap)
        self.ir_tex_max_age_s = float(ir_tex_max_age_s)
        self.tex_yaw_high = float(tex_yaw_high)
        self.tex_yaw_low = float(tex_yaw_low)
        self.tex_speed_high = float(tex_speed_high)
        self.tex_speed_low = float(tex_speed_low)
        self.speed_min_scale = float(speed_min_scale)
        self.k_info_rad = math.radians(float(k_info_deg))
        self.max_bias_rad = math.radians(float(max_bias_deg))
        self.max_cone_rad = math.radians(float(max_cone_deg))
        self.turn_branch_rad = math.radians(float(turn_branch_deg))
        self.ring_ema_alpha = float(ring_ema_alpha)
        self._ring = np.zeros(self.N_RING, dtype=np.float64)
        self._ring_w = np.zeros(self.N_RING, dtype=np.float64)
        self._last_tex_t = -1e9
        self._last_now_t = None

    def reset(self):
        self._ring.fill(0.0)
        self._ring_w.fill(0.0)
        self._last_tex_t = -1e9
        self._last_now_t = None

    @staticmethod
    def _opt_finite(d, key):
        val = d.get(key)
        if val is None:
            return None
        try:
            fv = float(val)
            return fv if math.isfinite(fv) else None
        except (TypeError, ValueError, OverflowError):
            return None

    def parse_ir_tex(self, ir_tex, now_t):
        """Validate .ir_texture.json / obs['ir_tex'] dict; returns clean dict or None if stale/invalid."""
        if not isinstance(ir_tex, dict) or not _finite(now_t):
            return None
        t_val = self._opt_finite(ir_tex, "t")
        if t_val is None:
            return None
        now_f = float(now_t)
        age = now_f - t_val
        if age > self.ir_tex_max_age_s or age < -0.5:
            return None
        clean = {"t": t_val}
        for key in ("tex", "L", "C", "R", "fast_n", "grid_cov", "clip"):
            fv = self._opt_finite(ir_tex, key)
            # The 4 x 5 camera grid reports a percentage, even for a saturated cell.
            if key == "tex" and fv is not None and fv > 100.0:
                return None
            if key in ("L", "C", "R") and fv is not None:
                fv = min(fv, 100.0)
            if fv is not None and fv >= 0.0:
                clean[key] = fv
            else:
                clean[key] = None
        if clean["tex"] is None and clean["C"] is None and clean["L"] is None and clean["R"] is None:
            return None
        return clean

    def _bearing_to_bin(self, bearing_rad):
        ang = wrap_pi(bearing_rad)
        if ang < 0.0:
            ang += 2.0 * math.pi
        return int(round(ang / self.RING_STEP_RAD)) % self.N_RING

    def update_texture(self, now_t, yaw, ir_tex):
        """Update 24x15 deg world-frame richness ring from fresh ir_tex telemetry."""
        if not _finite(now_t, yaw):
            return None
        now_f = float(now_t)
        if self._last_now_t is not None and now_f < self._last_now_t - 0.5:
            self._last_tex_t = -1e9
        self._last_now_t = now_f
        clean = self.parse_ir_tex(ir_tex, now_f)
        if clean is None:
            return None
        if clean["t"] <= self._last_tex_t - 1e-6:
            return clean
        self._last_tex_t = clean["t"]
        alpha = self.ring_ema_alpha
        # D430 87 deg horizontal FOV split into L (-29 deg), C (0 deg), R (+29 deg) in FRD (CW +).
        for offset_deg, key in ((-29.0, "L"), (0.0, "C"), (29.0, "R")):
            val = clean[key]
            if val is None:
                continue
            b_idx = self._bearing_to_bin(float(yaw) + math.radians(offset_deg))
            for k_off, w_mult in ((0, 1.0), (-1, 0.35), (1, 0.35)):
                bi = (b_idx + k_off) % self.N_RING
                if self._ring_w[bi] <= 1e-6:
                    self._ring[bi] = val
                    self._ring_w[bi] = w_mult
                else:
                    eff_a = alpha * w_mult
                    self._ring[bi] = (1.0 - eff_a) * self._ring[bi] + eff_a * val
                    self._ring_w[bi] = min(20.0, self._ring_w[bi] + w_mult)
        return clean

    def _arc_richness(self, yaw_start, direction, span_rad):
        """Mean world-ring richness over the arc swept from yaw_start in direction (+1 CW / -1 CCW)."""
        n_steps = max(2, int(round(span_rad / self.RING_STEP_RAD)))
        total = 0.0
        w_sum = 0.0
        for s in range(1, n_steps + 1):
            ang = yaw_start + float(direction) * min(span_rad, s * self.RING_STEP_RAD)
            bi = self._bearing_to_bin(ang)
            if self._ring_w[bi] > 1e-6:
                total += self._ring[bi]
                w_sum += 1.0
        if w_sum <= 0.0:
            return None
        return total / w_sum

    def choose_turn_dir(self, yaw, err, ir_tex=None, now_t=None):
        """L1: choose optimal CW (+1) or CCW (-1) direction for large turns (|err| >= turn_branch_deg)."""
        if not _finite(yaw, err):
            return 1
        err_f = float(err)
        default_dir = 1 if err_f >= 0.0 else -1
        if abs(err_f) < self.turn_branch_rad:
            return default_dir
        clean = self.parse_ir_tex(ir_tex, now_t) if (ir_tex is not None and now_t is not None) else None
        arc_cw = self._arc_richness(float(yaw), 1, max(abs(err_f), math.pi))
        arc_ccw = self._arc_richness(float(yaw), -1, max(abs(err_f), math.pi))
        live_r = clean["R"] if (clean is not None and clean["R"] is not None) else None
        live_l = clean["L"] if (clean is not None and clean["L"] is not None) else None

        cw_num, cw_w = 0.0, 0.0
        ccw_num, ccw_w = 0.0, 0.0
        if live_r is not None and live_l is not None:
            cw_num += 0.65 * live_r
            cw_w += 0.65
            ccw_num += 0.65 * live_l
            ccw_w += 0.65
        if arc_cw is not None:
            cw_num += 0.35 * arc_cw
            cw_w += 0.35
        if arc_ccw is not None:
            ccw_num += 0.35 * arc_ccw
            ccw_w += 0.35
        if cw_w <= 0.0 or ccw_w <= 0.0:
            return default_dir
        cw_sc = cw_num / cw_w
        ccw_sc = ccw_num / ccw_w
        if abs(cw_sc - ccw_sc) < 2.5:
            return default_dir
        return 1 if cw_sc > ccw_sc else -1

    def info_gain_yaw_bias(self, clean_tex):
        """L3: bounded Fisher-info yaw bias [-20 deg, +20 deg] steering toward richer L/R side."""
        if clean_tex is None:
            return 0.0
        lv = clean_tex.get("L")
        cv = clean_tex.get("C")
        rv = clean_tex.get("R")
        if lv is None or rv is None:
            return 0.0
        c_val = cv if cv is not None else 0.5 * (lv + rv)
        denom = lv + c_val + rv + 15.0
        if not math.isfinite(denom) or denom <= 1e-6:
            return 0.0
        raw = self.k_info_rad * (rv - lv) / denom
        if not math.isfinite(raw):
            return 0.0
        return max(-self.max_bias_rad, min(self.max_bias_rad, raw))

    def apply_info_bias(self, travel_bearing_rad, clean_tex):
        """Apply L3 info-gain yaw bias clamped strictly within +-35 deg of travel_bearing."""
        if not _finite(travel_bearing_rad):
            return 0.0, 0.0
        bias = self.info_gain_yaw_bias(clean_tex)
        bias = max(-self.max_cone_rad, min(self.max_cone_rad, bias))
        return wrap_pi(float(travel_bearing_rad) + bias), bias

    def clamp_to_safe_cone(self, travel_bearing_rad, candidate_yaw_rad):
        """Ensure |wrap_pi(candidate_yaw - travel_bearing)| <= max_cone_rad (35 deg)."""
        if not _finite(travel_bearing_rad, candidate_yaw_rad):
            return float(travel_bearing_rad) if _finite(travel_bearing_rad) else 0.0
        off = wrap_pi(float(candidate_yaw_rad) - float(travel_bearing_rad))
        off = max(-self.max_cone_rad, min(self.max_cone_rad, off))
        return wrap_pi(float(travel_bearing_rad) + off)

    def _ramp_scale(self, val, lo, hi, min_s):
        if val is None or not _finite(val):
            return 1.0
        vf = float(val)
        if vf <= lo:
            return float(min_s)
        if vf >= hi:
            return 1.0
        return float(min_s) + (1.0 - float(min_s)) * (vf - lo) / max(1.0, hi - lo)

    def evaluate(self, pos_source=None, vio_quality=None, n_feat=None,
                 ir_tex=None, now_t=None, yaw=None, yaw_rate_hint=0.0,
                 perception_aware=True, freeze_on_loss=True):
        """Compute unified L1-L4 active-perception policy dict.

        Backward compatibility: when pos_source is None and ir_tex is None/stale, returns
        pos_blind=False, yaw_scale=1.0, speed_scale=1.0, vio_marginal=False.
        """
        clean_tex = None
        if ir_tex is not None and now_t is not None:
            if yaw is not None and _finite(yaw):
                clean_tex = self.update_texture(now_t, yaw, ir_tex)
            else:
                clean_tex = self.parse_ir_tex(ir_tex, now_t)

        src_l = None
        if pos_source is not None:
            src_l = str(pos_source).strip().lower()
            # L4: unconditional blind-yaw freeze on holdover / none / land
            if freeze_on_loss and src_l in self.BLIND_SOURCES:
                return {
                    "pos_blind": True,
                    "src_l": src_l,
                    "yaw_scale": 0.0,
                    "tex_yaw_scale": 0.0,
                    "speed_scale": 1.0,
                    "vio_marginal": True,
                    "tex_fresh": clean_tex is not None,
                    "yaw_bias_rad": 0.0,
                    "dir_rich": None,
                    "ir_tex": clean_tex,
                }

        if not perception_aware:
            return {
                "pos_blind": False,
                "src_l": src_l,
                "yaw_scale": 1.0,
                "tex_yaw_scale": 1.0,
                "speed_scale": 1.0,
                "vio_marginal": False,
                "tex_fresh": clean_tex is not None,
                "yaw_bias_rad": 0.0,
                "dir_rich": None,
                "ir_tex": clean_tex,
            }

        eff_q = None
        if vio_quality is not None:
            try:
                qf = float(vio_quality)
                if math.isfinite(qf):
                    eff_q = qf
            except (TypeError, ValueError):
                eff_q = None
        eff_f = None
        if n_feat is not None:
            try:
                ff = float(n_feat)
                if math.isfinite(ff):
                    eff_f = ff
            except (TypeError, ValueError):
                eff_f = None

        eff_min_scale = self.yaw_min_scale
        if clean_tex is not None and clean_tex.get("tex") is not None and clean_tex["tex"] >= 20.0:
            eff_min_scale = max(eff_min_scale, 0.55)

        s_q = self._ramp_scale(eff_q, self.yaw_q_low, self.yaw_q_high, eff_min_scale)
        s_f = self._ramp_scale(eff_f, self.yaw_feat_low, self.yaw_feat_high, eff_min_scale)
        vio_scale = min(s_q, s_f)

        is_lidar = src_l in ("lidar", "lidar_r2")
        is_odom_bridge = (src_l == "lidar_odom")
        if is_lidar:
            vio_scale = max(vio_scale, 0.65)
        elif is_odom_bridge:
            vio_scale = min(vio_scale, self.lidar_odom_yaw_cap)

        # L2: predictive yaw-rate and speed throttle from directional IR texture richness
        tex_yaw_scale = 1.0
        speed_scale = 1.0
        dir_rich = None
        yaw_bias = 0.0
        if clean_tex is not None:
            c_val = clean_tex["C"]
            l_val = clean_tex["L"]
            r_val = clean_tex["R"]
            tex_val = clean_tex["tex"]
            yr_h = float(yaw_rate_hint) if _finite(yaw_rate_hint) else 0.0
            if yr_h > 1e-4:
                r_turn = r_val
            elif yr_h < -1e-4:
                r_turn = l_val
            elif l_val is not None and r_val is not None:
                r_turn = min(l_val, r_val)
            else:
                r_turn = r_val if r_val is not None else l_val
            cands = [v for v in (c_val, r_turn) if v is not None]
            if cands:
                dir_rich = min(cands)
                if not is_lidar:
                    tex_yaw_scale = self._ramp_scale(
                        dir_rich, self.tex_yaw_low, self.tex_yaw_high, eff_min_scale
                    )
            if tex_val is not None and not is_lidar:
                speed_scale = self._ramp_scale(
                    tex_val, self.tex_speed_low, self.tex_speed_high, self.speed_min_scale
                )
            yaw_bias = self.info_gain_yaw_bias(clean_tex)

        yaw_scale = min(vio_scale, tex_yaw_scale)
        if is_odom_bridge:
            yaw_scale = min(yaw_scale, self.lidar_odom_yaw_cap)

        vio_marginal = False
        if src_l is not None and not is_lidar:
            vio_marginal = (
                is_odom_bridge
                or (eff_q is not None and eff_q < self.yaw_q_high)
                or (eff_f is not None and eff_f < self.yaw_feat_high)
            )

        return {
            "pos_blind": False,
            "src_l": src_l,
            "yaw_scale": float(yaw_scale),
            "tex_yaw_scale": float(tex_yaw_scale),
            "speed_scale": float(speed_scale),
            "vio_marginal": bool(vio_marginal),
            "tex_fresh": clean_tex is not None,
            "yaw_bias_rad": float(yaw_bias),
            "dir_rich": dir_rich,
            "ir_tex": clean_tex,
        }
