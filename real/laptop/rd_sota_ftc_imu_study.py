#!/usr/bin/env python3
"""
SOTA 3-Motor Fault-Tolerant Control (INDI / Relaxed Hover / WLS) & PX4 v1.18
Dual-IMU / Notch Forensic Benchmark for the 3.087 kg Tarot T810 (Kakute H7).

Usage:
    PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning real/laptop/rd_sota_ftc_imu_study.py

Why these defaults:
- Tarot T810 physical parameters come directly from sim/models/t810_loaded_frame/model.sdf
  and real ULog sysid (docs/3motor-emergency-landing.md):
  m = 3.087 kg, I = diag(0.0370, 0.0328, 0.0551) kg*m^2, arm xy = 0.198 m (R = 0.280 m),
  T_max = 17.206 N/motor (T/W = 2.27 nominal, 2.55 fresh battery, 2.15 sagged),
  yaw moment constant c_q = 0.024 m, rotor lag tau_up = 0.065 s / tau_dn = 0.035 s,
  ESC/filter transport delay = 25 ms nominal (45 ms degraded).
- Part 1 re-verifies real ULogs (data_bench/fclog/log128, log131, log134 and Dec-15/16
  dual-IMU logs 13, 17, 19, 20, 25, 26, 27) read-only.
- Part 2 runs a 6-DoF quaternion rigid-body simulation (400 Hz physics/rate/allocator,
  100 Hz attitude/position, 50 Hz PB04 rangefinder with 20 ms lag) comparing:
    (A) baseline_0009    : 0009 PD + gyro FF + mixAirmodeRP + 0.0 s slew
    (B) current_0014     : 0014 PD + gyro FF + mixThreeMotor (0.15 cap) + climb_fade + 0.025 s slew
    (C) mueller_wls      : Mueller & D'Andrea (IJRR 2016) exact relaxed-hover + bounded WLS
    (D) sun_indi_wls     : Sun et al. (T-RO 2021) + Smeur (JGCD 2016) sync-LPF INDI + bounded WLS
    (E) sun_indi_guarded : sun_indi_wls + BDShot unloaded-prop / 2nd-failure fast-cut guard
- Part 3 runs a 16-point plant-uncertainty sweep (ESC delay x inertia mismatch) and built-in
  mathematical self-tests (unit-norm quaternions, WLS box bounds, exact 0009/0014 allocator match).
"""

import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants: 3.087 kg Tarot T810 (FRD body frame, NED world frame)
# ---------------------------------------------------------------------------
G0 = 9.80665
MASS_NOM = 3.087  # kg
I_NOM = np.array([0.0370, 0.0328, 0.0551], dtype=np.float64)  # kg*m^2
ARM_XY = 0.198  # m (R = 0.280 m)
T_MAX_NOM = 17.206  # N per motor (4*17.206 / (3.087*g) = 2.273 -> u_hover ~ 0.44)
C_Q = 0.024  # N*m / N (yaw reaction torque per N thrust, from t810_loaded_frame/model.sdf)
C_D_YAW = 0.0028  # N*m / (rad/s)^2 aerodynamic yaw drag (gives |wz| ~ 13-17 rad/s steady)
C_D_LIN = np.array([0.35, 0.35, 0.45], dtype=np.float64)  # N/(m/s) airframe translational drag
C_D_ROT = np.array([0.004, 0.004, 0.008], dtype=np.float64)  # N*m/(rad/s) linear rotational damping

# PX4 Quad-X rotor geometry (CA_ROTOR0..3):
# M0 (Motor 1, FR): (+1, +1), CCW (+1 yaw)
# M1 (Motor 2, RL): (-1, -1), CCW (+1 yaw) -- failed in log128, log131, log134
# M2 (Motor 3, FL): (+1, -1), CW  (-1 yaw)
# M3 (Motor 4, RR): (-1, +1), CW  (-1 yaw)
ROTOR_PX = np.array([+1.0, -1.0, +1.0, -1.0], dtype=np.float64)
ROTOR_PY = np.array([+1.0, -1.0, -1.0, +1.0], dtype=np.float64)
ROTOR_KM = np.array([+1.0, +1.0, -1.0, -1.0], dtype=np.float64)  # +1 CCW (+yaw), -1 CW (-yaw)
# Roll torque tau_x = -py * L_xy * T, Pitch torque tau_y = +px * L_xy * T
SR_SIGN = -ROTOR_PY  # [-1, +1, +1, -1]
SP_SIGN = +ROTOR_PX  # [+1, -1, +1, -1]


# ---------------------------------------------------------------------------
# Quaternion & rotation utilities (scalar-first [w, x, y, z], body->NED)
# ---------------------------------------------------------------------------
def quat_norm(q: np.ndarray) -> np.ndarray:
    n = math.sqrt(float(np.dot(q, q)))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_from_two_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Shortest-arc canonical quaternion rotating unit vector u -> unit vector v."""
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot < -0.999999:
        axis = np.cross(np.array([1.0, 0.0, 0.0]), u)
        if np.linalg.norm(axis) < 1e-3:
            axis = np.cross(np.array([0.0, 1.0, 0.0]), u)
        axis /= np.linalg.norm(axis)
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
    cr = np.cross(u, v)
    q = np.array([1.0 + dot, cr[0], cr[1], cr[2]], dtype=np.float64)
    q = quat_norm(q)
    return -q if q[0] < 0.0 else q


def body_tilt_deg(q: np.ndarray) -> float:
    R = quat_to_dcm(q)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))


# ---------------------------------------------------------------------------
# 2nd-order Butterworth low-pass filter (for synchronized INDI: Smeur 2016)
# ---------------------------------------------------------------------------
class BiquadLPF:
    """Direct Form II Transposed 2nd-order Butterworth LPF (per-channel vectorized)."""

    def __init__(self, cutoff_hz: float, sample_hz: float, dim: int):
        k = math.tan(math.pi * cutoff_hz / sample_hz)
        norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
        self.b0 = k * k * norm
        self.b1 = 2.0 * self.b0
        self.b2 = self.b0
        self.a1 = 2.0 * (k * k - 1.0) * norm
        self.a2 = (1.0 - math.sqrt(2.0) * k + k * k) * norm
        self.z1 = np.zeros(dim, dtype=np.float64)
        self.z2 = np.zeros(dim, dtype=np.float64)

    def reset(self, val: np.ndarray) -> None:
        v = np.asarray(val, dtype=np.float64)
        self.z1 = v * (self.b1 + self.b2 - self.a1 - self.a2)
        self.z2 = v * (self.b2 - self.a2)

    def update(self, x: np.ndarray) -> np.ndarray:
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


# ---------------------------------------------------------------------------
# Control Allocators: 0009 mixAirmodeRP, 0014 mixThreeMotor, SOTA Active-Set WLS
# ---------------------------------------------------------------------------
def mix_4motor_normal(tx: float, ty: float, tz_yaw: float, thrust_z: float) -> np.ndarray:
    """Standard normalized 4-motor PX4 mixer (matches FT_3MOT_TAU_SCL=9.48 Nm, u in [0, 1])."""
    s = 1.0 / math.sqrt(2.0)
    u = np.array([
        -thrust_z + s * (-tx + ty) + 0.25 * tz_yaw,
        -thrust_z + s * (+tx - ty) + 0.25 * tz_yaw,
        -thrust_z + s * (+tx + ty) - 0.25 * tz_yaw,
        -thrust_z + s * (-tx - ty) - 0.25 * tz_yaw,
    ], dtype=np.float64)
    return np.clip(u, 0.0, 1.0)


def mix_3motor_0009_airmode_rp(tx: float, ty: float, thrust_z: float, fail_idx: int = 1) -> np.ndarray:
    """Exact reproduction of PX4 0009 mixAirmodeRP() for M1 (index 1) failed.

    Verified against real ULogs:
    - log128 +0.550s: tx=+0.40, ty=+0.13, -4*tz=2.597 -> u=[0, 0, 1.000, 0.251] (flight: 0.254)
    - log131 +0.525s: tx=+0.26, ty=-0.26, -4*tz=0.486 -> u=[0, 0, 0.611, 0.611] (flight: 0.607/0.614)
    """
    assert fail_idx == 1, "Simulator uses M1 (Motor 2, Rear-Left) matching log128/131/134"
    rt2 = math.sqrt(2.0)
    # 3-motor pseudoinverse normalized by 4-motor scale:
    u_opp = rt2 * (ty - tx)
    u_p1 = -2.0 * thrust_z + rt2 * tx  # M2 (FL)
    u_p2 = -2.0 * thrust_z - rt2 * ty  # M3 (RR)
    # mixAirmodeRP: desaturate along thrust vector [0, 0, 1, 1] ONLY on pair,
    # then clip u_opp independently (leaving phantom thrust when u_opp < 0, and
    # collapsing u_p2 when u_p1 > 1.0!).
    # Step 1: clip opposite motor without removing compensatory shift from pair
    u0 = max(0.0, min(1.0, u_opp))
    # Step 2: desaturate pair using thrust_z direction to preserve (u_p1 - u_p2)
    hi = max(u_p1, u_p2)
    lo = min(u_p1, u_p2)
    if hi > 1.0:
        shift = hi - 1.0
        u_p1 -= shift
        u_p2 -= shift
    elif lo < 0.0:
        shift = -lo
        u_p1 += shift
        u_p2 += shift
    return np.array([u0, 0.0, max(0.0, min(1.0, u_p1)), max(0.0, min(1.0, u_p2))], dtype=np.float64)


def mix_3motor_0014(tx: float, ty: float, thrust_z: float, fail_idx: int = 1) -> np.ndarray:
    """Exact reproduction of 0014 ControlAllocationSequentialDesaturation::mixThreeMotor().

    Verified against real ULog log134:
    - +0.500s: tx=+0.01, ty=+0.00, -4*tz=1.719 -> sum(u2,u3)=1.719 exact
    - +0.850..1.200s: tx=+1.0, ty=+1.0, tz=-0.48..-1.0 -> u=[0, 0, 1.000, 0.700] exact
    """
    assert fail_idx == 1
    rt2 = math.sqrt(2.0)
    u0 = rt2 * (ty - tx)
    u2 = -2.0 * thrust_z + rt2 * tx
    u3 = -2.0 * thrust_z - rt2 * ty

    # 1. Remove phantom thrust shift when u0 clips
    if u0 < 0.0:
        delta = u0
        u0 = 0.0
        u2 += 0.5 * delta
        u3 += 0.5 * delta
    elif u0 > 1.0:
        delta = u0 - 1.0
        u0 = 1.0
        u2 += 0.5 * delta
        u3 += 0.5 * delta

    # 2. Preserve collective thrust with max_hi_sacrifice = 0.15
    t_pair = 0.5 * (u2 + u3)
    diff = 0.5 * (u2 - u3)
    t_c = max(0.0, min(1.0, t_pair))
    max_hi_sacrifice = 0.15
    upper_need = min(abs(diff), max_hi_sacrifice)
    if t_c + upper_need > 1.0:
        t_c = max(0.0, 1.0 - upper_need)
    diff_lo = max(-t_c, t_c - 1.0)
    diff_hi = min(1.0 - t_c, t_c)
    diff_c = max(diff_lo, min(diff_hi, diff))
    return np.array([u0, 0.0, max(0.0, min(1.0, t_c + diff_c)), max(0.0, min(1.0, t_c - diff_c))], dtype=np.float64)


def solve_wls_3motor(
    B3: np.ndarray,
    v_des: np.ndarray,
    w_v: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    u_pref: np.ndarray,
    gamma: float = 1e-3,
    max_iter: int = 8,
) -> np.ndarray:
    """Exact primal active-set Weighted Least Squares (WLS) for 3 surviving rotors.

    Minimizes: || diag(w_v) (B3 u - v_des) ||^2 + gamma * || u - u_pref ||^2
    subject to: u_min <= u <= u_max  (dimension 3 -> exact solution in <= 6 steps, < 8 us on Cortex-M7).
    Implements the active-set WLS formulation of Härkegård (CDC 2002) & Sun et al. (IEEE T-RO 2021).
    """
    # Normal equations: H u = g
    WB = B3 * w_v[:, None]
    Wv = v_des * w_v
    H = WB.T @ WB + gamma * np.eye(3)
    g = WB.T @ Wv + gamma * u_pref

    # Start from clipped unconstrained solution
    u = np.clip(np.linalg.solve(H, g), u_min, u_max)
    # Active set: 0 = free, -1 = lower bound, +1 = upper bound
    W = np.zeros(3, dtype=np.int32)
    for i in range(3):
        if u[i] <= u_min[i] + 1e-9:
            u[i] = u_min[i]
            W[i] = -1
        elif u[i] >= u_max[i] - 1e-9:
            u[i] = u_max[i]
            W[i] = +1

    for _ in range(max_iter):
        free = np.where(W == 0)[0]
        fixed = np.where(W != 0)[0]
        if len(free) > 0:
            rhs = g[free] - (H[np.ix_(free, fixed)] @ u[fixed] if len(fixed) > 0 else 0.0)
            p_free = np.linalg.solve(H[np.ix_(free, free)], rhs) - u[free]
        else:
            p_free = np.zeros(0)

        # Check step feasibility on free variables
        alpha = 1.0
        block_idx = -1
        block_sign = 0
        for idx_pos, i in enumerate(free):
            pi = p_free[idx_pos]
            if pi < -1e-12:
                step = (u_min[i] - u[i]) / pi
                if step < alpha:
                    alpha = step
                    block_idx = i
                    block_sign = -1
            elif pi > 1e-12:
                step = (u_max[i] - u[i]) / pi
                if step < alpha:
                    alpha = step
                    block_idx = i
                    block_sign = +1

        if len(free) > 0:
            u[free] = np.clip(u[free] + max(0.0, alpha) * p_free, u_min[free], u_max[free])

        if block_idx >= 0 and alpha < 1.0 - 1e-9:
            W[block_idx] = block_sign
            u[block_idx] = u_min[block_idx] if block_sign < 0 else u_max[block_idx]
            continue

        # Optimal on current working set -> check KKT multipliers on active bounds
        grad = H @ u - g
        worst_val = -1e-9
        drop_idx = -1
        for i in fixed:
            # For lower bound (W=-1), KKT requires grad[i] >= 0; for upper (W=+1), grad[i] <= 0
            lam = grad[i] if W[i] < 0 else -grad[i]
            if lam < worst_val:
                worst_val = lam
                drop_idx = i
        if drop_idx < 0:
            break
        W[drop_idx] = 0

    return np.clip(u, u_min, u_max)


# ---------------------------------------------------------------------------
# Mueller & D'Andrea (IJRR 2016) Exact Relaxed Hover Equilibrium Solver
# ---------------------------------------------------------------------------
def solve_mueller_relaxed_hover(
    mass: float,
    inertia: np.ndarray,
    arm_xy: float,
    t_max: float,
    c_q: float,
    c_d_yaw: float,
    fail_idx: int = 1,
) -> Dict[str, float]:
    """Compute exact Mueller & D'Andrea (IJRR 2016) 3-motor relaxed hover equilibrium.

    Solves coupled nonlinear equilibrium for (theta_star, wz_star, u_opp_star, u_pair_star):
      - Gyroscopic torque balances opposite-motor moment:
          (Iz - I_xy) * omega_s^2 * sin(th) * cos(th) = sqrt(2) * L_xy * T_opp
      - Vertical force balance:
          (T_opp + 2 * T_pair) * cos(th) = m * g
      - Steady yaw drag balance (M0 CCW +c_q, M2/M3 CW -c_q):
          c_q * (2 * T_pair - T_opp) = c_d_yaw * |omega_z|^2 + C_D_ROT_z * |omega_z|
    Chooses theta_star to maximize pairwise saturation margin while keeping orbit radius small.
    """
    I_xy = 0.5 * (inertia[0] + inertia[1])
    Iz = inertia[2]
    best = None
    for th_deg in np.linspace(4.0, 22.0, 37):
        th = math.radians(th_deg)
        c_th = math.cos(th)
        s_th = math.sin(th)
        T_tot = mass * G0 / c_th
        # Fixed-point iterate (omega_s, T_opp)
        omega_s = -14.0
        for _ in range(30):
            tau_gyro = (Iz - I_xy) * (omega_s ** 2) * s_th * c_th
            T_opp = max(0.0, min(0.5 * T_tot, tau_gyro / (math.sqrt(2.0) * arm_xy)))
            T_pair = 0.5 * (T_tot - T_opp)
            net_yaw_tau = max(0.01, c_q * (2.0 * T_pair - T_opp))
            # Solve c_d_yaw * w^2 + C_D_ROT[2] * w = net_yaw_tau
            b = C_D_ROT[2]
            w_mag = (-b + math.sqrt(b * b + 4.0 * c_d_yaw * net_yaw_tau)) / (2.0 * c_d_yaw)
            omega_s = -w_mag / max(c_th, 0.5)
        u_opp = T_opp / t_max
        u_pair = T_pair / t_max
        margin = min(1.0 - u_pair, u_opp)  # headroom on both diagonal pair and opposite motor
        orbit_r = G0 * math.tan(th) / max(omega_s ** 2, 1.0)
        # Prefer high margin with small orbit radius (< 2 cm) and moderate tilt (<= 16 deg)
        score = margin - 0.004 * max(0.0, th_deg - 15.0) - 0.5 * orbit_r
        cand = {
            "theta_deg": float(th_deg),
            "omega_s": float(omega_s),
            "wz_eq": float(omega_s * c_th),
            "u_opp": float(u_opp),
            "u_pair": float(u_pair),
            "margin": float(margin),
            "orbit_r_m": float(orbit_r),
            "score": float(score),
        }
        if best is None or cand["score"] > best["score"]:
            best = cand
    return best


# ---------------------------------------------------------------------------
# 6-DoF Simulation Scenario & Result Data Structures
# ---------------------------------------------------------------------------
@dataclass
class Scenario:
    name: str
    desc: str
    init_alt_m: float = 1.21
    init_vel_ned: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    t_max_scale: float = 1.0  # 1.0 -> u_hover=0.44; 1.12 -> fresh (0.39); 0.94 -> sag (0.47)
    inertia_scale: float = 1.0
    cg_offset_m: Tuple[float, float] = (0.0, 0.0)
    motor_asym: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    esc_delay_s: float = 0.0125  # nominal DShot300 + ESC frame delay (~12.5 ms)
    tau_up: float = 0.065
    tau_dn: float = 0.035
    tau_coast_fail: float = 0.120  # unbraked prop coast-down on ESC power/signal loss (matches log128/log134)
    detect_delay_s: float = 0.085
    gust_accel_ned: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    init_roll_pitch_deg: Tuple[float, float] = (0.0, 0.0)
    m3_propslip_at_s: Optional[float] = None  # log134 secondary CW prop slip on M2 (Motor 3)
    m3_propslip_thrust_frac: float = 0.08
    max_time_s: float = 5.5


@dataclass
class SimResult:
    scenario: str
    controller: str
    survived: bool
    end_reason: str
    td_vz_ms: float
    td_tilt_deg: float
    peak_tilt_deg: float
    max_climb_m: float
    steady_wz_rads: float
    xy_drift_m: float
    cut_alt_m: float
    cut_time_s: float
    peak_du_20ms: float
    compute_us_per_tick: float
    t_end_s: float


# ---------------------------------------------------------------------------
# 6-DoF Closed-Loop Tarot T810 Fault-Tolerant Flight Simulator
# ---------------------------------------------------------------------------
def run_sim(sc: Scenario, controller: str) -> SimResult:
    dt = 0.0025  # 400 Hz physics & rate/allocator loop
    n_steps = int(sc.max_time_s / dt)
    fail_idx = 1  # Motor 2 (Rear-Left, index 1) fails at t = 0.20 s
    t_fault = 0.20
    t_detect = t_fault + sc.detect_delay_s

    # True plant parameters (controller only knows nominal unless noted)
    m = MASS_NOM
    I_true = I_NOM * sc.inertia_scale
    I_inv_true = 1.0 / I_true
    t_max_true = T_MAX_NOM * sc.t_max_scale * np.array(sc.motor_asym, dtype=np.float64)
    cg_x, cg_y = sc.cg_offset_m

    # Nominal controller model parameters (deliberately NOT updated for S5 mismatch!)
    I_nom = I_NOM.copy()
    t_max_nom = T_MAX_NOM
    tau_scl_nom = 9.48  # FT_3MOT_TAU_SCL

    # Exact Mueller equilibrium for nominal T810
    eq_mueller = solve_mueller_relaxed_hover(MASS_NOM, I_nom, ARM_XY, t_max_nom, C_Q, C_D_YAW, fail_idx)

    # Physical 3-motor effectiveness matrix B3_nom (maps u=[u0, u2, u3] -> [tau_x, tau_y, T_up])
    # tau_x = L * T_max * (-u0 + u2 - u3)
    # tau_y = L * T_max * (+u0 + u2 - u3)
    # T_up  = T_max * (u0 + u2 + u3)
    L_T = ARM_XY * t_max_nom
    B3_nom = np.array([
        [-L_T, +L_T, -L_T],
        [+L_T, +L_T, -L_T],
        [t_max_nom, t_max_nom, t_max_nom],
    ], dtype=np.float64)

    # Initial steady hover state
    u_hover_true = (m * G0) / float(np.sum(t_max_true))
    u_hover_est = u_hover_true  # EKF hover thrust learned before fault
    pos = np.array([0.0, 0.0, -sc.init_alt_m], dtype=np.float64)
    vel = np.array(sc.init_vel_ned, dtype=np.float64)
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    omega = np.zeros(3, dtype=np.float64)
    omega_dot = np.zeros(3, dtype=np.float64)
    accel_body = np.array([0.0, 0.0, -G0], dtype=np.float64)

    # ESC delay ring buffer & asymmetric rotor thrust lag state
    delay_steps = max(1, int(round(sc.esc_delay_s / dt)))
    u_cmd_buf = [np.full(4, u_hover_true, dtype=np.float64) for _ in range(delay_steps)]
    u_slew = np.full(4, u_hover_true, dtype=np.float64)
    f_rotor = np.full(4, u_hover_true, dtype=np.float64)  # normalized thrust state [0..1]
    esc_rpm = np.full(4, 5600.0, dtype=np.float64)

    # PB04 rangefinder 20 ms lag buffer (updated at 50 Hz; mounted 0.10 m above landing gear feet,
    # matching preflight.py "standing reads ~20 cm" / SITL Cut Alt 0.06-0.09 m at FT_3MOT_CUT_H=0.17 m)
    pb04_gear_offset = 0.10
    rng_buf = [sc.init_alt_m + pb04_gear_offset] * 8  # 8 * 2.5 ms = 20 ms
    pb04_alt = sc.init_alt_m + pb04_gear_offset

    # Optional initial roll/pitch disturbance at fault onset (e.g. gust/maneuver)
    if sc.init_roll_pitch_deg != (0.0, 0.0):
        r0 = math.radians(sc.init_roll_pitch_deg[0]) * 0.5
        p0 = math.radians(sc.init_roll_pitch_deg[1]) * 0.5
        qr0 = np.array([math.cos(r0), math.sin(r0), 0.0, 0.0])
        qp0 = np.array([math.cos(p0), 0.0, math.sin(p0), 0.0])
        q = quat_norm(quat_mul(qr0, qp0))

    # Controller states
    ftc_active = False
    motors_cut = False
    cut_alt = -1.0
    cut_time = -1.0
    end_reason = "timeout"

    # Outer loop states (100 Hz)
    rates_sp = np.zeros(3, dtype=np.float64)
    rates_sp_time = 0.0
    thrust_z_sp = -u_hover_est
    att_sp_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    vel_xy_lpf = np.array([vel[0], vel[1]], dtype=np.float64)
    vz_int = 0.0
    rate_int = np.zeros(3, dtype=np.float64)

    # Synchronized INDI states (Sun et al. IEEE T-RO 2021 + Smeur et al. JGCD 2016)
    # BOTH IMU (omega, accel_z) AND live BDShot300 eRPM u_meas = (rpm/9200)^2 pass through the
    # IDENTICAL 2nd-order Butterworth LPF G_f(s) at 6 Hz (Residual-INDI) or 12 Hz (Naive-INDI)
    # so ESC delay & rotor lag cancel out identically.
    indi_fc_hz = 12.0 if controller == "naive_indi_wls" else 6.0
    lpf_omega = BiquadLPF(indi_fc_hz, 1.0 / dt, 3)
    lpf_az = BiquadLPF(indi_fc_hz, 1.0 / dt, 1)
    lpf_u3 = BiquadLPF(indi_fc_hz, 1.0 / dt, 3)
    lpf_omega.reset(np.zeros(3))
    lpf_az.reset(np.array([-G0]))
    lpf_u3.reset(np.full(3, u_hover_true))
    omega_f_prev = np.zeros(3, dtype=np.float64)

    # Guard state for secondary prop-slip / runaway detection (controller E)
    slip_timer = 0.0
    runaway_timer = 0.0

    # Metrics
    peak_tilt = 0.0
    max_alt = sc.init_alt_m
    wz_samples: List[float] = []
    u_hist_20ms: List[np.ndarray] = [u_slew.copy()] * 8
    peak_du_20ms = 0.0
    ctrl_time_total = 0.0
    ctrl_ticks = 0

    # Failed arm unit vector (M1: (-1, -1)/sqrt(2))
    ux_fail = ROTOR_PX[fail_idx] / math.sqrt(2.0)
    uy_fail = ROTOR_PY[fail_idx] / math.sqrt(2.0)

    for step in range(n_steps):
        t = step * dt
        alt = -pos[2]
        if alt > max_alt:
            max_alt = alt

        # Check ground impact (touchdown at alt <= 0.0)
        if step > 10 and alt <= 0.0:
            if not motors_cut:
                end_reason = "impact_powered"
            else:
                end_reason = "touchdown_after_cut"
            break

        # Update PB04 rangefinder (20 ms lag + tilt projection + 0.10 m gear offset)
        R = quat_to_dcm(q)
        cos_tilt = max(0.25, float(R[2, 2]))
        rng_buf.append(max(0.0, (alt + pb04_gear_offset) / cos_tilt))
        raw_rng = rng_buf.pop(0)
        if step % 8 == 0:  # 50 Hz PB04
            pb04_alt = raw_rng * cos_tilt

        # Failure detection activation
        if not ftc_active and t >= t_detect:
            ftc_active = True
            rate_int[:] = 0.0
            vz_int = 0.0
            # Re-sync INDI filters cleanly on mode transition using live BDShot eRPM
            u3_meas = np.clip(np.array([esc_rpm[0], esc_rpm[2], esc_rpm[3]]) / 9200.0, 0.0, 1.5) ** 2
            lpf_u3.reset(np.clip(u3_meas, 0.0, 1.0))
            lpf_omega.reset(omega)
            lpf_az.reset(np.array([accel_body[2]]))
            omega_f_prev = omega.copy()

        # Proactive near-ground motor cut (Commander.cpp: FT_3MOT_CUT_H=0.17, VZ=1.0, MS=150)
        if ftc_active and not motors_cut:
            if (t - t_detect) >= 0.150 and pb04_alt <= 0.170 and vel[2] <= 1.20:
                motors_cut = True
                cut_alt = alt
                cut_time = t - t_detect

        # Secondary prop-slip / runaway guard (controllers: mueller_wls_guarded, sun_indi_guarded)
        if controller in ("mueller_wls_guarded", "sun_indi_guarded") and ftc_active and not motors_cut:
            # 1. BDShot eRPM unloaded-prop / 2nd-failure detector:
            #    surviving pair M2 vs M3: commanded >= 0.45 and overspeeds > 10,800 rpm & > 1.28x peer
            u_p2, u_p3 = u_slew[2], u_slew[3]
            r_p2, r_p3 = esc_rpm[2], esc_rpm[3]
            pair_overspeed = (
                (u_p2 > 0.45 and r_p2 > 10800.0 and r_p2 > 1.28 * max(r_p3, 1000.0))
                or (u_p3 > 0.45 and r_p3 > 10800.0 and r_p3 > 1.28 * max(r_p2, 1000.0))
            )
            if pair_overspeed:
                slip_timer += dt
            else:
                slip_timer = max(0.0, slip_timer - 2.0 * dt)
            # 2. Unrecoverable roll/pitch runaway backup (|w_xy| > 6.5 rad/s & tilt > 40 deg for 50 ms)
            w_xy = math.hypot(omega[0], omega[1])
            if w_xy > 6.5 and body_tilt_deg(q) > 40.0:
                runaway_timer += dt
            else:
                runaway_timer = max(0.0, runaway_timer - 2.0 * dt)

            if slip_timer >= 0.015 or runaway_timer >= 0.050:
                motors_cut = True
                cut_alt = alt
                cut_time = t - t_detect
                end_reason = "guard_cut_2nd_fail"

        # -------------------------------------------------------------------
        # Controller execution (timed for CPU budget benchmark)
        # -------------------------------------------------------------------
        t_c0 = time.perf_counter()

        # 100 Hz Outer Position + Reduced-Attitude Loop
        if step % 4 == 0:
            if not ftc_active:
                # Normal 4-motor hover hold (NED: +z is DOWN, so alt too low -> negative vz_sp)
                alt_err = sc.init_alt_m - alt
                vz_sp = max(-1.0, min(1.0, -1.0 * alt_err))
                az_ned_sp = 4.0 * (vz_sp - vel[2])
                a_up_norm = max(0.2 * G0, min(1.8 * G0, G0 - az_ned_sp))
                thrust_z_sp = max(-0.95, min(-0.08, -(u_hover_est * a_up_norm / G0)))
                att_sp_q = np.array([1.0, 0.0, 0.0, 0.0])
                # Normal attitude P
                q_err = quat_mul(quat_conj(q), att_sp_q)
                if q_err[0] < 0.0:
                    q_err = -q_err
                rates_sp = np.array([7.0 * 2.0 * q_err[1], 7.0 * 2.0 * q_err[2], 2.8 * 2.0 * q_err[3]])
            else:
                # 3-motor emergency descent (FT_3MOT_DESC_VZ = 0.80 m/s, TILT_MX = 10 deg)
                # Smoothly lower target descent near ground so touchdown is soft
                vz_sp = 0.80 if alt > 0.45 else max(0.45, 0.80 * (alt / 0.45))
                vz_err = vz_sp - vel[2]  # positive means we need to descend faster (less thrust)
                vz_int = max(-0.25, min(0.25, vz_int + 0.01 * 0.6 * vz_err))
                # NED acceleration setpoint: negative az_ned = upward force
                az_ned_sp = 3.2 * vz_err + vz_int  # +downward accel
                a_up_sp = max(0.15 * G0, min(1.90 * G0, G0 - az_ned_sp))

                # Horizontal velocity damping (FT_3MOT_TILT_MX = 10 deg, 1.7 Hz LPF)
                alpha_v = 0.01 / (0.01 + 1.0 / (2.0 * math.pi * 1.7))
                vel_xy_lpf += alpha_v * (vel[:2] - vel_xy_lpf)
                ax_sp = -0.85 * vel_xy_lpf[0]
                ay_sp = -0.85 * vel_xy_lpf[1]
                max_lat = a_up_sp * math.tan(math.radians(10.0))
                lat_norm = math.hypot(ax_sp, ay_sp)
                if lat_norm > max_lat and lat_norm > 1e-6:
                    ax_sp *= max_lat / lat_norm
                    ay_sp *= max_lat / lat_norm

                # Desired thrust unit vector d_W (points down along -thrust in NED)
                d_W = np.array([-ax_sp, -ay_sp, a_up_sp], dtype=np.float64)
                d_W /= np.linalg.norm(d_W)
                att_sp_q = quat_from_two_vectors(np.array([0.0, 0.0, 1.0]), d_W)

                # Primary axis n_B (fair matched outer gain att_p = 2.8 to avoid spinning coning)
                abs_wz = abs(omega[2])
                if controller in ("baseline_0009", "current_0014"):
                    ptilt_scale = max(0.25, min(1.0, 0.25 + 0.75 * ((abs_wz - 3.0) / 6.5)))
                    theta_n = ptilt_scale * math.radians(14.0)
                    att_p = 2.8
                else:
                    eq_th = eq_mueller["theta_deg"]
                    ptilt_scale = max(0.25, min(1.0, 0.25 + 0.75 * ((abs_wz - 3.0) / 6.5)))
                    theta_n = ptilt_scale * math.radians(eq_th)
                    att_p = 2.8

                n_B = np.array([ux_fail * math.sin(theta_n), uy_fail * math.sin(theta_n), math.cos(theta_n)])
                # Reduced primary-axis attitude error (AttitudeControl::updateReducedPrimaryAxis)
                d_B = R.T @ d_W
                q_red = quat_from_two_vectors(n_B, d_B)
                eq_red = 2.0 * q_red[1:4]
                eq_red = eq_red - float(np.dot(eq_red, n_B)) * n_B
                tilt_rate_sp = eq_red * att_p
                tr_norm = float(np.linalg.norm(tilt_rate_sp))
                if tr_norm > 3.84:
                    tilt_rate_sp *= 3.84 / tr_norm
                rates_sp = tilt_rate_sp + float(np.dot(omega, n_B)) * n_B
                rates_sp_time = t

                # Collective thrust command
                hth_3m = max(0.32 if controller != "baseline_0009" else 0.42, min(0.60, u_hover_est * 1.05))
                # Map desired upward acceleration to normalized PX4 thrust_z in [-1, 0]
                tz_raw = -(hth_3m * (a_up_sp / G0)) / max(math.cos(theta_n), 0.70)
                if controller == "baseline_0009":
                    b_tilt = body_tilt_deg(q)
                    spinup_thr = -0.52 if (abs_wz < 6.0 and b_tilt > 18.0) else (-0.45 if abs_wz < 5.0 else 0.0)
                    thrust_z_sp = max(-1.0, min(-0.12, min(tz_raw, spinup_thr)))
                elif controller == "current_0014":
                    b_tilt = body_tilt_deg(q)
                    climb_fade = max(0.0, min(1.0, (vel[2] + 0.35) / 0.45))
                    spinup_base = -0.45 if (abs_wz < 5.0 and b_tilt > 18.0) else (-0.42 if abs_wz < 4.5 else 0.0)
                    thrust_z_sp = max(-1.0, min(-0.12, min(tz_raw, spinup_base * climb_fade)))
                elif controller in ("mueller_wls", "mueller_wls_guarded"):
                    # Mueller & D'Andrea physical thrust command scaled by learned pre-fault hover thrust
                    # (no blind climb boost; exact force projection along primary axis n_B)
                    thrust_z_sp = max(-1.0, min(-0.10, -(u_hover_est * (a_up_sp / G0)) / max(math.cos(theta_n), 0.70)))
                else:
                    # Sun INDI: physical upward force target in Newtons (closed on accel_z directly!)
                    T_des_N = m * a_up_sp / max(math.cos(theta_n), 0.70)
                    thrust_z_sp = -T_des_N / (4.0 * t_max_nom)

        # 400 Hz Inner Rate Loop + Control Allocation
        if motors_cut:
            u_raw = np.zeros(4, dtype=np.float64)
        elif not ftc_active:
            rate_err = rates_sp - omega
            rate_int = np.clip(rate_int + dt * 0.24 * rate_err, -0.3, 0.3)
            tq = np.array([
                0.14 * rate_err[0] + rate_int[0] - 0.0036 * omega_dot[0],
                0.14 * rate_err[1] + rate_int[1] - 0.0036 * omega_dot[1],
                0.20 * rate_err[2] + rate_int[2],
            ])
            u_raw = mix_4motor_normal(tq[0], tq[1], tq[2], thrust_z_sp)
        else:
            abs_wz = abs(omega[2])
            if controller in ("baseline_0009", "current_0014"):
                # Exact 0009/0014 spinning-frame phase lead + PD + open-loop gyroscopic FF
                ptilt_scale = max(0.25, min(1.0, 0.25 + 0.75 * ((abs_wz - 3.0) / 6.5)))
                theta_n = ptilt_scale * math.radians(14.0)
                n_B = np.array([ux_fail * math.sin(theta_n), uy_fail * math.sin(theta_n), math.cos(theta_n)])
                dt_sp = max(0.0, min(0.015, t - rates_sp_time))
                wz_n = float(np.dot(omega, n_B))
                tau_lead = 0.045 * max(0.0, min(1.0, (abs(wz_n) - 3.0) / 7.0))
                w_perp = rates_sp - float(np.dot(rates_sp, n_B)) * n_B
                d_ang = wz_n * (dt_sp + tau_lead)
                w_perp_rot = w_perp * math.cos(-d_ang) + np.cross(n_B, w_perp) * math.sin(-d_ang)
                rates_eff = w_perp_rot + wz_n * n_B

                err = rates_eff - omega
                tx = 0.22 * err[0] - 0.0045 * omega_dot[0]
                ty = 0.22 * err[1] - 0.0045 * omega_dot[1]
                tau_gyro = np.cross(omega, I_nom * omega) / tau_scl_nom
                tx = max(-1.0, min(1.0, tx + tau_gyro[0]))
                ty = max(-1.0, min(1.0, ty + tau_gyro[1]))

                if controller == "baseline_0009":
                    u_raw = mix_3motor_0009_airmode_rp(tx, ty, thrust_z_sp, fail_idx)
                else:
                    u_raw = mix_3motor_0014(tx, ty, thrust_z_sp, fail_idx)

            elif controller in ("mueller_wls", "mueller_wls_guarded"):
                # Mueller & D'Andrea (IJRR 2016) reduced-attitude LQR + exact physical torque + WLS
                eq_th = eq_mueller["theta_deg"]
                ptilt_scale = max(0.25, min(1.0, 0.25 + 0.75 * ((abs_wz - 3.0) / 6.5)))
                theta_n = ptilt_scale * math.radians(eq_th)
                n_B = np.array([ux_fail * math.sin(theta_n), uy_fail * math.sin(theta_n), math.cos(theta_n)])

                # Spinning-frame phase-lead rotation around n_B
                dt_sp = max(0.0, min(0.015, t - rates_sp_time))
                wz_n = float(np.dot(omega, n_B))
                tau_lead = 0.045 * max(0.0, min(1.0, (abs(wz_n) - 3.0) / 7.0))
                w_perp = rates_sp - float(np.dot(rates_sp, n_B)) * n_B
                d_ang = wz_n * (dt_sp + tau_lead)
                w_perp_rot = w_perp * math.cos(-d_ang) + np.cross(n_B, w_perp) * math.sin(-d_ang)
                rates_eff = w_perp_rot + wz_n * n_B

                # Physical desired angular accel matched to T810 bandwidth (K_w = 46 s^-1, K_d = 1.05)
                w_err = rates_eff - omega
                alpha_des = 46.0 * w_err - 1.05 * omega_dot
                tau_des = I_nom * alpha_des + np.cross(omega, I_nom * omega)
                T_des = max(0.40 * m * G0, min(1.95 * m * G0, -4.0 * t_max_nom * thrust_z_sp))
                v_des = np.array([tau_des[0], tau_des[1], T_des], dtype=np.float64)

                # Adaptive thrust-protected WLS priority (continuous generalization of 0014's 0.15 cap;
                # preserves collective braking when descending fast while releasing full authority > 30 deg!)
                tilt_now = body_tilt_deg(q)
                w_att = 3.2 if tilt_now < 30.0 else 5.0
                w_thr = 2.00 if (vel[2] > 0.75 and tilt_now < 30.0) else 1.35
                u_pref = np.array([eq_mueller["u_opp"], eq_mueller["u_pair"], eq_mueller["u_pair"]])
                u3 = solve_wls_3motor(
                    B3_nom, v_des, np.array([w_att, w_att, w_thr]),
                    np.zeros(3), np.ones(3), u_pref, gamma=1e-3
                )
                u_raw = np.array([u3[0], 0.0, u3[1], u3[2]], dtype=np.float64)

            elif controller == "naive_indi_wls":
                # Ablation: Pure Naive INDI without instantaneous gyroscopic FF or high-freq D lead
                # (demonstrates why LPF phase lag on omega x I*omega hurts 40-50 ms delay margin!)
                eq_th = eq_mueller["theta_deg"]
                ptilt_scale = max(0.25, min(1.0, 0.25 + 0.75 * ((abs_wz - 3.0) / 6.5)))
                theta_n = ptilt_scale * math.radians(eq_th)
                n_B = np.array([ux_fail * math.sin(theta_n), uy_fail * math.sin(theta_n), math.cos(theta_n)])

                u3_meas = np.clip(np.array([esc_rpm[0], esc_rpm[2], esc_rpm[3]]) / 9200.0, 0.0, 1.0) ** 2
                omega_f = lpf_omega.update(omega)
                alpha_f = (omega_f - omega_f_prev) / dt
                omega_f_prev = omega_f.copy()
                az_f = float(lpf_az.update(np.array([accel_body[2]]))[0])
                u_f3 = lpf_u3.update(u3_meas)

                dt_sp = max(0.0, min(0.015, t - rates_sp_time))
                wz_n = float(np.dot(omega_f, n_B))
                tau_lead = 0.038 * max(0.0, min(1.0, (abs(wz_n) - 3.0) / 7.0))
                w_perp = rates_sp - float(np.dot(rates_sp, n_B)) * n_B
                d_ang = wz_n * (dt_sp + tau_lead)
                w_perp_rot = w_perp * math.cos(-d_ang) + np.cross(n_B, w_perp) * math.sin(-d_ang)
                rates_eff = w_perp_rot + wz_n * n_B

                alpha_des = 42.0 * (rates_eff - omega)
                T_des = max(0.40 * m * G0, min(1.95 * m * G0, -4.0 * t_max_nom * thrust_z_sp))
                dv = np.array([
                    I_nom[0] * (alpha_des[0] - alpha_f[0]),
                    I_nom[1] * (alpha_des[1] - alpha_f[1]),
                    m * (T_des / m - (-az_f)),
                ], dtype=np.float64)
                v_target = B3_nom @ u_f3 + dv
                tilt_now = body_tilt_deg(q)
                w_att = 3.2 if tilt_now < 30.0 else 5.0
                w_thr = 2.00 if (vel[2] > 0.75 and tilt_now < 30.0) else 1.35
                u_pref = np.array([eq_mueller["u_opp"], eq_mueller["u_pair"], eq_mueller["u_pair"]])
                u3 = solve_wls_3motor(
                    B3_nom, v_target, np.array([w_att, w_att, w_thr]),
                    np.zeros(3), np.ones(3), u_pref, gamma=1e-3
                )
                u_raw = np.array([u3[0], 0.0, u3[1], u3[2]], dtype=np.float64)

            else:
                # Sun et al. (T-RO 2021) + Smeur et al. (JGCD 2016):
                # Feedforward-Augmented Residual INDI (BDShot-synchronized 6 Hz LPF) + Active-Set WLS
                eq_th = eq_mueller["theta_deg"]
                ptilt_scale = max(0.25, min(1.0, 0.25 + 0.75 * ((abs_wz - 3.0) / 6.5)))
                theta_n = ptilt_scale * math.radians(eq_th)
                n_B = np.array([ux_fail * math.sin(theta_n), uy_fail * math.sin(theta_n), math.cos(theta_n)])

                # Synchronized 6 Hz Butterworth filtering of gyro, accel_z, and live BDShot eRPM
                u3_meas = np.clip(np.array([esc_rpm[0], esc_rpm[2], esc_rpm[3]]) / 9200.0, 0.0, 1.0) ** 2
                omega_f = lpf_omega.update(omega)
                alpha_f = (omega_f - omega_f_prev) / dt
                omega_f_prev = omega_f.copy()
                az_f = float(lpf_az.update(np.array([accel_body[2]]))[0])
                u_f3 = lpf_u3.update(u3_meas)

                # Phase-lead compensated rate target around n_B
                dt_sp = max(0.0, min(0.015, t - rates_sp_time))
                wz_n = float(np.dot(omega, n_B))
                tau_lead = 0.045 * max(0.0, min(1.0, (abs(wz_n) - 3.0) / 7.0))
                w_perp = rates_sp - float(np.dot(rates_sp, n_B)) * n_B
                d_ang = wz_n * (dt_sp + tau_lead)
                w_perp_rot = w_perp * math.cos(-d_ang) + np.cross(n_B, w_perp) * math.sin(-d_ang)
                rates_eff = w_perp_rot + wz_n * n_B

                # Analytical gyroscopic FF (0 ms lag) + Residual-INDI disturbance cancellation:
                # Cancels CG offset, inertia mismatch, motor asymmetry, blade drag, and instant battery sag!
                gyro_f = np.cross(omega_f, I_nom * omega_f)
                gyro_now = np.cross(omega, I_nom * omega)
                tau_res_x = max(-1.2, min(1.2, 0.65 * (I_nom[0] * alpha_f[0] + gyro_f[0] - float(np.dot(B3_nom[0], u_f3)))))
                tau_res_y = max(-1.2, min(1.2, 0.65 * (I_nom[1] * alpha_f[1] + gyro_f[1] - float(np.dot(B3_nom[1], u_f3)))))
                thr_res_z = max(-10.0, min(10.0, 0.85 * (m * (-az_f) - float(np.dot(B3_nom[2], u_f3)))))

                alpha_des = 46.0 * (rates_eff - omega) - 1.05 * omega_dot
                T_des = max(0.40 * m * G0, min(1.95 * m * G0, -4.0 * t_max_nom * thrust_z_sp))
                v_target = np.array([
                    I_nom[0] * alpha_des[0] + gyro_now[0] - tau_res_x,
                    I_nom[1] * alpha_des[1] + gyro_now[1] - tau_res_y,
                    T_des - thr_res_z,
                ], dtype=np.float64)

                tilt_now = body_tilt_deg(q)
                w_att = 3.2 if tilt_now < 30.0 else 5.0
                w_thr = 2.00 if (vel[2] > 0.75 and tilt_now < 30.0) else 1.35
                u_pref = np.array([eq_mueller["u_opp"], eq_mueller["u_pair"], eq_mueller["u_pair"]])
                u3 = solve_wls_3motor(
                    B3_nom, v_target, np.array([w_att, w_att, w_thr]),
                    np.zeros(3), np.ones(3), u_pref, gamma=1e-3
                )
                u_raw = np.array([u3[0], 0.0, u3[1], u3[2]], dtype=np.float64)

        # Actuator slew rate limiter (ControlAllocator.cpp)
        if motors_cut:
            u_slew[:] = 0.0
        else:
            if not ftc_active:
                slew_t = 0.080  # CA_R0_SLEW = 0.08 s normal
            elif controller == "baseline_0009":
                slew_t = 0.0  # 0009 bypassed slew to 0 s
            else:
                slew_t = 0.025  # 0014 / SOTA 25 ms emergency slew
            for i in range(4):
                if ftc_active and i == fail_idx:
                    u_slew[i] = 0.0
                elif slew_t <= 1e-6:
                    u_slew[i] = u_raw[i]
                else:
                    max_step = dt / slew_t
                    u_slew[i] += max(-max_step, min(max_step, u_raw[i] - u_slew[i]))
            u_slew = np.clip(u_slew, 0.0, 1.0)

        ctrl_time_total += time.perf_counter() - t_c0
        ctrl_ticks += 1

        # Track peak 20 ms command step (prop-nut torque-shock proxy)
        u_prev_20 = u_hist_20ms.pop(0)
        u_hist_20ms.append(u_slew.copy())
        if ftc_active and not motors_cut:
            du = float(np.max(np.abs(u_slew - u_prev_20)))
            if du > peak_du_20ms:
                peak_du_20ms = du

        # -------------------------------------------------------------------
        # True 6-DoF Plant Physics Step (with true ESC delay, rotor lag, faults)
        # -------------------------------------------------------------------
        u_cmd_buf.append(u_slew.copy())
        u_plant = u_cmd_buf.pop(0).copy()

        # Inject Motor 2 (index 1) complete loss at t_fault
        if t >= t_fault:
            u_plant[fail_idx] = 0.0

        # Asymmetric first-order thrust dynamics per rotor
        # Unbraked failed motor coasts down with tau_coast_fail (matches log128/log134 az & wd decay)
        for i in range(4):
            if t >= t_fault and i == fail_idx:
                tau_i = sc.tau_coast_fail
            else:
                tau_i = sc.tau_up if u_plant[i] >= f_rotor[i] else sc.tau_dn
            f_rotor[i] += (dt / (tau_i + dt)) * (u_plant[i] - f_rotor[i])

        # Compute physical rotor thrusts & BDShot eRPMs (T_i = k_T * omega_i^2 instantaneously;
        # BDShot300 telemetry adds ~4 ms transport lag).
        # Optional post-fault high-current battery sag (I*R_int drop when 2 rotors pull 2.2x current).
        T_vec = t_max_true * f_rotor
        slipped = (sc.m3_propslip_at_s is not None and t >= (t_detect + sc.m3_propslip_at_s))
        for i in range(4):
            if i == 2 and slipped:
                # Secondary CW prop slip on M3 (log134): thrust collapses, unloaded motor rockets -> 14,200 RPM!
                T_vec[2] *= sc.m3_propslip_thrust_frac
                rpm_unloaded = 14200.0 * max(0.0, u_plant[2])
                esc_rpm[2] += (dt / (0.015 + dt)) * (rpm_unloaded - esc_rpm[2])
            elif i == fail_idx and t >= t_fault:
                esc_rpm[i] *= math.exp(-dt / 0.06)
            else:
                rpm_loaded = 9200.0 * math.sqrt(max(0.0, f_rotor[i]))
                esc_rpm[i] += (dt / (0.004 + dt)) * (rpm_loaded - esc_rpm[i])

        # Forces & torques in FRD body frame (including CG offset and aero drag)
        T_tot = float(np.sum(T_vec))
        # Rotor positions shifted by CG offset: r_i = (px*L - cg_x, py*L - cg_y)
        tau_x = float(np.sum(-(ROTOR_PY * ARM_XY - cg_y) * T_vec))
        tau_y = float(np.sum(+(ROTOR_PX * ARM_XY - cg_x) * T_vec))
        tau_z = float(np.sum(ROTOR_KM * C_Q * T_vec)) - C_D_YAW * abs(omega[2]) * omega[2]
        tau_body = np.array([tau_x, tau_y, tau_z], dtype=np.float64) - C_D_ROT * omega

        # Rotational dynamics: I * omega_dot = tau - omega x (I * omega)
        omega_dot = I_inv_true * (tau_body - np.cross(omega, I_true * omega))
        omega = omega + dt * omega_dot

        # Quaternion kinematics: q_dot = 0.5 * q * [0, omega]
        q_dot = 0.5 * quat_mul(q, np.array([0.0, omega[0], omega[1], omega[2]]))
        q = quat_norm(q + dt * q_dot)

        # Translational dynamics in NED
        R = quat_to_dcm(q)
        thrust_ned = R @ np.array([0.0, 0.0, -T_tot])
        drag_ned = -C_D_LIN * vel
        gust_ned = np.array(sc.gust_accel_ned, dtype=np.float64) if t >= t_fault else np.zeros(3)
        acc_ned = thrust_ned / m + drag_ned / m + np.array([0.0, 0.0, G0]) + gust_ned
        # Specific force measured by accelerometer in body frame: R^T * (acc_ned - g_ned)
        accel_body = R.T @ (acc_ned - np.array([0.0, 0.0, G0]))

        vel = vel + dt * acc_ned
        pos = pos + dt * vel

        # Track metrics after fault
        if t >= t_fault:
            tilt = body_tilt_deg(q)
            if tilt > peak_tilt:
                peak_tilt = tilt
            if ftc_active and not motors_cut and (t - t_detect) > 0.35:
                wz_samples.append(abs(omega[2]))

    td_vz = float(vel[2])
    td_tilt = body_tilt_deg(q)
    steady_wz = float(np.median(wz_samples)) if wz_samples else abs(float(omega[2]))
    xy_drift = math.hypot(float(pos[0]), float(pos[1]))
    max_climb = max(0.0, max_alt - sc.init_alt_m)
    us_per_tick = 1e6 * ctrl_time_total / max(ctrl_ticks, 1)

    # Survival criteria:
    # - Single-motor loss (S1-S5): upright soft touchdown (td_vz <= 1.45 m/s, td_tilt <= 28 deg, max_climb <= 0.25 m)
    # - Double adjacent failure (S6 log134 prop slip, physically unflyable):
    #   guard cut ALL motors dead in-air (cut_alt > 0.50 m) AND prevented powered inverted flip (peak_tilt < 90 deg)
    if sc.m3_propslip_at_s is not None:
        survived = motors_cut and (cut_alt > 0.50) and (peak_tilt < 90.0)
    else:
        survived = (td_vz <= 1.45) and (td_tilt <= 28.0) and (max_climb <= 0.25)

    return SimResult(
        scenario=sc.name,
        controller=controller,
        survived=survived,
        end_reason=end_reason,
        td_vz_ms=td_vz,
        td_tilt_deg=td_tilt,
        peak_tilt_deg=peak_tilt,
        max_climb_m=max_climb,
        steady_wz_rads=steady_wz,
        xy_drift_m=xy_drift,
        cut_alt_m=cut_alt,
        cut_time_s=cut_time,
        peak_du_20ms=peak_du_20ms,
        compute_us_per_tick=us_per_tick,
        t_end_s=t,
    )


# ---------------------------------------------------------------------------
# Part 1: Read-Only Real ULog Forensic Verification (if data_bench present)
# ---------------------------------------------------------------------------
def verify_real_ulogs() -> None:
    try:
        from pyulog import ULog
    except ImportError:
        print("[Part 1] pyulog not installed; skipping real ULog verification.")
        return

    print("=" * 98)
    print("PART 1: READ-ONLY REAL ULOG FORENSIC VERIFICATION (Tarot T810 / Kakute H7 PX4 v1.18)")
    print("=" * 98)

    # 1A: 3-Motor real fault activations (log128, log131, log134)
    ftc_logs = [
        ("log128", "data_bench/fclog/log128_20000101_070108.ulg"),
        ("log131", "data_bench/fclog/log131_20000101_070158.ulg"),
        ("log134", "data_bench/fclog/log134_20000101_070402.ulg"),
    ]
    print("\n--- 1A. Real 3-Motor FTC Flights (log128, log131, log134) ---")
    print(f"{'Log':<7} {'Alt0(m)':>7} {'MaxH(m)':>7} {'MaxVz':>6} {'MinWz':>7} {'Max|Wxy|':>8} "
          f"{'u2/u3 @ +0.55s':>15} {'u2/u3 @ +1.00s':>15} {'M3/M4 RPM peak':>17} {'Allocator'}")
    for tag, path in ftc_logs:
        if not os.path.exists(path):
            print(f"{tag:<7} (missing {path})")
            continue
        u = ULog(path, ["failure_detector_status", "vehicle_local_position", "vehicle_angular_velocity",
                        "actuator_motors", "vehicle_thrust_setpoint", "esc_status"])
        fd = u.get_dataset("failure_detector_status").data
        idx0 = np.where(fd["motor_failure_mask"] != 0)[0][0]
        t0 = fd["timestamp"][idx0] * 1e-6
        lp = u.get_dataset("vehicle_local_position").data
        t_lp = lp["timestamp"] * 1e-6 - t0
        win = (t_lp >= 0.0) & (t_lp <= 1.4)
        alt0 = float(-lp["z"][np.argmin(np.abs(t_lp))])
        max_h = float(np.max(-lp["z"][win]))
        max_vz = float(np.max(lp["vz"][win]))

        av = u.get_dataset("vehicle_angular_velocity").data
        t_av = av["timestamp"] * 1e-6 - t0
        win_v = (t_av >= 0.0) & (t_av <= 1.35)
        min_wz = float(np.min(av["xyz[2]"][win_v]))
        max_wxy = float(np.max(np.hypot(av["xyz[0]"][win_v], av["xyz[1]"][win_v])))

        am = u.get_dataset("actuator_motors").data
        t_am = am["timestamp"] * 1e-6 - t0
        i55 = np.argmin(np.abs(t_am - 0.55))
        i10 = np.argmin(np.abs(t_am - 1.00))
        u55 = f"{am['control[2]'][i55]:.3f}/{am['control[3]'][i55]:.3f}"
        u10 = f"{am['control[2]'][i10]:.3f}/{am['control[3]'][i10]:.3f}"

        rpm_str = "no BDShot"
        if any(d.name == "esc_status" for d in u.data_list):
            es = u.get_dataset("esc_status").data
            t_es = es["timestamp"] * 1e-6 - t0
            we = (t_es >= 0.0) & (t_es <= 1.30)
            r2 = int(np.max(es["esc[2].esc_rpm"][we]))
            r3 = int(np.max(es["esc[3].esc_rpm"][we]))
            rpm_str = f"{r2}/{r3}"

        # Identify allocator by exact telemetry signature
        th = u.get_dataset("vehicle_thrust_setpoint").data
        t_th = th["timestamp"] * 1e-6 - t0
        i50 = np.argmin(np.abs(t_am - 0.50))
        ih50 = np.argmin(np.abs(t_th - 0.50))
        sum23_50 = float(am["control[2]"][i50] + am["control[3]"][i50])
        m4tz_50 = float(-4.0 * th["xyz[2]"][ih50])
        if abs(am["control[2]"][i10] - 1.0) < 1e-3 and abs(am["control[3]"][i10] - 0.70) < 0.005:
            alloc_sig = "0014 mixThreeMotor!"
        elif sum23_50 > m4tz_50 + 0.3:
            alloc_sig = "0009 (phantom climb)"
        else:
            alloc_sig = "0009 (thrust collapse)"

        print(f"{tag:<7} {alt0:7.2f} {max_h:7.2f} {max_vz:6.2f} {min_wz:7.2f} {max_wxy:8.2f} "
              f"{u55:>15} {u10:>15} {rpm_str:>17} {alloc_sig}")

    # 1B: Dual-IMU vibration & 41 Hz / 64 Hz structural resonance audit (Dec-15/16)
    imu_logs = [
        ("log13", "data_bench/fclog/fc_20261215/log13_20000101_070700.ulg"),
        ("log17", "data_bench/fclog/fc_20261216/log17_20000101_070604.ulg"),
        ("log19", "data_bench/fclog/fc_20261216_2/log19_20000101_070430.ulg"),
        ("log20", "data_bench/fclog/fc_20261216_3/log20_20000101_070404.ulg"),
        ("log25", "data_bench/fclog/fc_20261216_4/log25_20000101_070206.ulg"),
        ("log26", "data_bench/fclog/fc_20261216_6/log26_20000101_070456.ulg"),
        ("log27", "data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg"),
    ]
    print("\n--- 1B. Dual-IMU Vibration, Notch Config, 41 Hz Mode & CPU Load (Dec-15/16) ---")
    print(f"{'Log':<6} {'DNF':>3} {'FFT':>3} {'NF0':>4} {'ICM_avib':>9} {'BMI_avib':>9} "
          f"{'ICM_gvib':>9} {'BMI_gvib':>9} {'VAV_25_48':>9} {'du0_rms':>8} {'CPU_med/max':>12}")
    for tag, path in imu_logs:
        if not os.path.exists(path):
            continue
        u = ULog(path, ["actuator_motors", "vehicle_imu_status", "vehicle_angular_velocity", "cpuload"])
        p = u.initial_parameters
        dnf = int(p.get("IMU_GYRO_DNF_EN", -1))
        fft_en = int(p.get("IMU_GYRO_FFT_EN", -1))
        nf0 = float(p.get("IMU_GYRO_NF0_FRQ", 0.0))

        am = u.get_dataset("actuator_motors").data
        t_am = am["timestamp"] * 1e-6
        u_mean = 0.25 * (am["control[0]"] + am["control[1]"] + am["control[2]"] + am["control[3]"])
        air = np.where(u_mean > 0.25)[0]
        t_lo, t_hi = t_am[air[0]] + 3.0, t_am[air[-1]] - 2.0

        # Motor chatter du0_rms
        m_am = (t_am >= t_lo) & (t_am <= t_hi)
        du0_rms = float(np.sqrt(np.mean(np.diff(am["control[0]"][m_am]) ** 2)))

        # Dual-IMU vibration metrics (instance 0 = ICM42688P, instance 1 = BMI088)
        avib = [float("nan"), float("nan")]
        gvib = [float("nan"), float("nan")]
        for d in u.data_list:
            if d.name == "vehicle_imu_status" and d.multi_id in (0, 1):
                ts = d.data["timestamp"] * 1e-6
                mk = (ts >= t_lo) & (ts <= t_hi)
                if np.any(mk):
                    avib[d.multi_id] = float(np.median(d.data["accel_vibration_metric"][mk]))
                    gvib[d.multi_id] = float(np.median(d.data["gyro_vibration_metric"][mk]))

        # VAV pitch-axis RMS in structural band 25-48 Hz
        av = u.get_dataset("vehicle_angular_velocity").data
        t_av = av["timestamp"] * 1e-6
        mv = (t_av >= t_lo) & (t_av <= t_hi)
        wy = av["xyz[1]"][mv]
        fs = 1.0 / float(np.median(np.diff(t_av[mv])))
        freqs = np.fft.rfftfreq(len(wy), d=1.0 / fs)
        spec = np.abs(np.fft.rfft(wy - np.mean(wy))) / max(len(wy), 1)
        band = (freqs >= 25.0) & (freqs <= 48.0)
        # Parseval band RMS (one-sided power = 2 * |X|^2)
        vav_band_rms = float(np.sqrt(2.0 * np.sum(spec[band] ** 2)))

        cpu = u.get_dataset("cpuload").data
        t_c = cpu["timestamp"] * 1e-6
        mc = (t_c >= t_lo) & (t_c <= t_hi)
        c_med = 100.0 * float(np.median(cpu["load"][mc]))
        c_max = 100.0 * float(np.max(cpu["load"][mc]))

        print(f"{tag:<6} {dnf:3d} {fft_en:3d} {nf0:4.0f} {avib[0]:9.2f} {avib[1]:9.2f} "
              f"{gvib[0]:9.4f} {gvib[1]:9.4f} {vav_band_rms:9.3f} {du0_rms:8.4f} {c_med:5.1f}/{c_max:5.1f}%")


# ---------------------------------------------------------------------------
# Part 3: Built-In Self-Tests (Algebraic & Physics Verification)
# ---------------------------------------------------------------------------
def run_self_tests() -> None:
    # 1. Exact verification of 0009 mixAirmodeRP against log128 & log131
    u_128 = mix_3motor_0009_airmode_rp(0.40, 0.13, -2.597 / 4.0)
    assert abs(u_128[2] - 1.0) < 1e-9 and abs(u_128[3] - 0.251) < 0.005, f"log128 mismatch: {u_128}"
    u_131 = mix_3motor_0009_airmode_rp(0.26, -0.26, -0.486 / 4.0)
    assert abs(u_131[2] - 0.611) < 0.005 and abs(u_131[3] - 0.611) < 0.005, f"log131 mismatch: {u_131}"

    # 2. Exact verification of 0014 mixThreeMotor against log134
    u_134_sat = mix_3motor_0014(1.0, 1.0, -0.77)
    assert abs(u_134_sat[2] - 1.0) < 1e-9 and abs(u_134_sat[3] - 0.70) < 1e-9, f"log134 mismatch: {u_134_sat}"
    u_134_low = mix_3motor_0014(0.26, -0.26, -0.486 / 4.0)
    assert abs((u_134_low[2] + u_134_low[3]) - 0.486) < 1e-6, f"phantom thrust not removed: {u_134_low}"

    # 3. Active-set WLS box constraint & KKT optimality check
    L_T = ARM_XY * T_MAX_NOM
    B3 = np.array([[-L_T, L_T, -L_T], [L_T, L_T, -L_T], [T_MAX_NOM, T_MAX_NOM, T_MAX_NOM]])
    w_v = np.array([3.8, 3.8, 0.28])
    for v_test in [
        np.array([0.0, 0.0, MASS_NOM * G0]),
        np.array([2.5, -2.5, 15.0]),  # impossible negative opposite-motor demand
        np.array([4.0, 4.0, 35.0]),   # saturated diagonal pair
    ]:
        u_sol = solve_wls_3motor(B3, v_test, w_v, np.zeros(3), np.ones(3), np.array([0.15, 0.8, 0.8]))
        assert np.all(u_sol >= -1e-9) and np.all(u_sol <= 1.0 + 1e-9), f"WLS out of bounds: {u_sol}"
        # Compare objective against random feasible perturbations
        def obj(u):
            r = w_v * (B3 @ u - v_test)
            d = u - np.array([0.15, 0.8, 0.8])
            return float(np.dot(r, r) + 1e-3 * np.dot(d, d))
        j_opt = obj(u_sol)
        rng = np.random.default_rng(42)
        for _ in range(50):
            cand = np.clip(u_sol + rng.normal(0.0, 0.03, size=3), 0.0, 1.0)
            assert obj(cand) >= j_opt - 1e-7, f"WLS non-optimal: {obj(cand)} < {j_opt}"

    # 4. Quaternion shortest-arc alignment check
    n = np.array([-0.17, -0.17, 0.970])
    n /= np.linalg.norm(n)
    d = np.array([0.1, -0.2, 0.974])
    d /= np.linalg.norm(d)
    qr = quat_from_two_vectors(n, d)
    assert abs(np.linalg.norm(qr) - 1.0) < 1e-12
    assert np.linalg.norm(quat_to_dcm(qr) @ n - d) < 1e-10


def main() -> int:
    t0_wall = time.perf_counter()
    run_self_tests()

    # Part 1: Real ULogs
    verify_real_ulogs()

    # Mueller & D'Andrea (IJRR 2016) analytical Tarot T810 relaxed hover equilibrium
    eq = solve_mueller_relaxed_hover(MASS_NOM, I_NOM, ARM_XY, T_MAX_NOM, C_Q, C_D_YAW, fail_idx=1)
    print("\n" + "=" * 98)
    print("PART 2: 6-DoF TAROT T810 (3.087 kg) 3-MOTOR FTC BENCHMARK (6 CONTROLLERS x 6 SCENARIOS)")
    print("=" * 98)
    print(
        f"Mueller & D'Andrea (IJRR 2016) exact T810 equilibrium (M1 lost): "
        f"theta*={eq['theta_deg']:.1f} deg, wz*={eq['wz_eq']:.2f} rad/s, "
        f"u_opp*={eq['u_opp']:.3f}, u_pair*={eq['u_pair']:.3f}, "
        f"headroom={eq['margin']:.3f}, orbit_r={eq['orbit_r_m']*100:.2f} cm"
    )

    scenarios = [
        Scenario(
            name="S1_log128_1p21m",
            desc="1.21 m hover, nominal T/W=2.27 (u_h=0.44), M1 loss + 12 deg tilt (log128 twin)",
            init_alt_m=1.21, t_max_scale=1.00, init_roll_pitch_deg=(-10.0, 8.0), detect_delay_s=0.090,
        ),
        Scenario(
            name="S2_log131_highTW",
            desc="1.13 m hover, fresh battery T/W=2.70 (u_h=0.37), M1 loss (log131 climb twin)",
            init_alt_m=1.13, t_max_scale=1.19, detect_delay_s=0.080,
        ),
        Scenario(
            name="S3_low_1p05_gust",
            desc="1.05 m AGL, 1.0 m/s fwd + 1.5 m/s^2 lateral gust, M1 loss",
            init_alt_m=1.05, init_vel_ned=(1.0, 0.0, 0.0), gust_accel_ned=(0.0, 1.5, 0.0),
            t_max_scale=1.00, detect_delay_s=0.090,
        ),
        Scenario(
            name="S4_3p0m_sag_35ms",
            desc="3.00 m AGL, sagged batt T/W=2.14 (u_h=0.47) + 35 ms ESC delay",
            init_alt_m=3.00, t_max_scale=0.94, esc_delay_s=0.035, detect_delay_s=0.090,
        ),
        Scenario(
            name="S5_mismatch_cg",
            desc="1.80 m AGL, +55% inertia (CAD vs log134!), 2.5 cm CG, 15% asym, 35 ms delay",
            init_alt_m=1.80, inertia_scale=1.55, cg_offset_m=(0.025, -0.020),
            motor_asym=(0.95, 1.00, 1.08, 0.93), esc_delay_s=0.035, detect_delay_s=0.090,
        ),
        Scenario(
            name="S6_log134_propslip",
            desc="1.46 m AGL, M1 loss + secondary M3 CW prop slip at +0.52 s (log134 twin)",
            init_alt_m=1.46, t_max_scale=1.05, detect_delay_s=0.080,
            m3_propslip_at_s=0.52, m3_propslip_thrust_frac=0.08,
        ),
    ]
    controllers = [
        "baseline_0009",
        "current_0014",
        "mueller_wls",
        "mueller_wls_guarded",
        "sun_indi_wls",
        "sun_indi_guarded",
    ]

    all_res: List[SimResult] = []
    for sc in scenarios:
        print(f"\n[{sc.name}] {sc.desc}")
        print(f"  {'Controller':<19} {'Pass':>4} {'EndReason':<19} {'TD_Vz':>6} {'Climb':>6} "
              f"{'TD_Tlt':>6} {'Pk_Tlt':>6} {'|Wz|':>5} {'XY_m':>5} {'CutH':>5} {'du20':>5} {'us/tk':>6}")
        for ctrl in controllers:
            r = run_sim(sc, ctrl)
            all_res.append(r)
            p_str = "PASS" if r.survived else "FAIL"
            cut_s = f"{r.cut_alt_m:5.2f}" if r.cut_alt_m >= 0 else "  -- "
            print(f"  {r.controller:<19} {p_str:>4} {r.end_reason:<19} {r.td_vz_ms:6.2f} {r.max_climb_m:6.2f} "
                  f"{r.td_tilt_deg:6.1f} {r.peak_tilt_deg:6.1f} {r.steady_wz_rads:5.1f} {r.xy_drift_m:5.2f} "
                  f"{cut_s} {r.peak_du_20ms:5.2f} {r.compute_us_per_tick:6.1f}")

    # Aggregate summary table
    print("\n--- 2B. Aggregate Summary Across S1-S5 (Single-Motor) and S1-S6 (All) ---")
    print(f"{'Controller':<19} {'S1-S5':>6} {'S1-S6':>6} {'Med_Vz(S1-5)':>13} {'Max_Vz(S1-5)':>13} "
          f"{'MaxClimb':>9} {'MaxTdTilt':>10} {'S6_TdTilt':>10} {'Py_us/tk':>9}")
    for ctrl in controllers:
        rs_all = [r for r in all_res if r.controller == ctrl]
        rs_5 = [r for r in rs_all if r.scenario != "S6_log134_propslip"]
        r6 = [r for r in rs_all if r.scenario == "S6_log134_propslip"][0]
        p5 = sum(r.survived for r in rs_5)
        p6 = sum(r.survived for r in rs_all)
        med_vz = float(np.median([r.td_vz_ms for r in rs_5]))
        max_vz = float(np.max([r.td_vz_ms for r in rs_5]))
        max_cl = float(np.max([r.max_climb_m for r in rs_5]))
        max_tl = float(np.max([r.td_tilt_deg for r in rs_5]))
        med_us = float(np.median([r.compute_us_per_tick for r in rs_all]))
        print(f"{ctrl:<19} {p5:4d}/5 {p6:4d}/6 {med_vz:10.2f} m/s {max_vz:10.2f} m/s "
              f"{max_cl:7.2f} m {max_tl:7.1f} deg {r6.td_tilt_deg:7.1f} deg {med_us:6.1f} us")

    # Part 3: 16-Point Robustness Sweep (ESC delay x Inertia mismatch + CG shift)
    print("\n" + "=" * 98)
    print("PART 3: 16-POINT ROBUSTNESS SWEEP (ESC Delay [20..50 ms] x Inertia [0.75..1.50x] + 2 cm CG)")
    print("=" * 98)
    delays = [0.020, 0.030, 0.040, 0.050]
    inertias = [0.75, 1.00, 1.25, 1.50]
    sweep_ctrls = ["current_0014", "mueller_wls", "naive_indi_wls", "sun_indi_wls"]
    print(f"{'Controller':<15} {'Pass/16':>8} {'Med_Vz':>8} {'Max_Vz':>8} {'Med_Tilt':>9} {'Max_Tilt':>9} {'Max_Climb':>10}")
    for ctrl in sweep_ctrls:
        s_res = []
        for dly in delays:
            for isc in inertias:
                sc = Scenario(
                    name=f"sw_d{int(dly*1000)}_i{int(isc*100)}",
                    desc="sweep",
                    init_alt_m=1.60,
                    t_max_scale=1.00,
                    inertia_scale=isc,
                    cg_offset_m=(0.020, -0.015),
                    motor_asym=(0.96, 1.00, 1.06, 0.94),
                    esc_delay_s=dly,
                    detect_delay_s=0.085,
                )
                s_res.append(run_sim(sc, ctrl))
        n_pass = sum(r.survived for r in s_res)
        print(
            f"{ctrl:<15} {n_pass:5d}/16 "
            f"{np.median([r.td_vz_ms for r in s_res]):6.2f}ms "
            f"{np.max([r.td_vz_ms for r in s_res]):6.2f}ms "
            f"{np.median([r.td_tilt_deg for r in s_res]):6.1f}deg "
            f"{np.max([r.td_tilt_deg for r in s_res]):6.1f}deg "
            f"{np.max([r.max_climb_m for r in s_res]):8.2f} m"
        )

    print(f"\nAll self-tests PASSED. Total wall time: {time.perf_counter() - t0_wall:.2f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
