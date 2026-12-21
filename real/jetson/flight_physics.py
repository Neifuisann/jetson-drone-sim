#!/usr/bin/env python3
"""Online flight physics, 1-RC battery RLS, wind observer, and motor/ESC fault monitor.

Pure Python 3.6.9 + NumPy (zero pymavlink, zero scipy), < 0.05 ms/step on Jetson Nano.
Designed for the Tarot T810 4S quadcopter + Kakute H7 (PX4 v1.18) + Jetson Nano stack,
and used both online (Jetson executive/supervisor) and offline (real/laptop/flight_report.py).

Two independent, streaming-capable observers are provided:

1. OnlineBatteryModel (Matched-Prefilter 1-RC Battery RLS + LiPo OCV-SoC Endurance):
   - Applies matched 1.0 s EMA prefiltering to BOTH terminal voltage V(t) and current I(t)
     (suppresses Kakute H7's 167-239 mV 5 Hz ESC switching ripple with zero relative phase lag).
   - Tracks ohmic resistance R_0, resting open-circuit voltage V_oc, and slow 1-RC polarization
     voltage V_rc (tau_1 = 20.0 s, R_1 adaptive/bounded around 0.008 ohm in [0.005, 0.015] ohm)
     via a Joseph-form 2-state RLS/RW-KF on x = [V_oc, R_0] with Coulomb-predicted OCV drift.
   - Clamps R_0 in [0.012, 0.150] ohm and gates R_0 covariance updates on active flight load
     (I_f >= 8.0 A), rolling 2.0 s current std < 3.0 A, and |I_raw - I_f| < 3.0 A. This prevents
     both log17's 10.9 A unfiltered current ripple attenuation and ground ADC spike bias.
   - Estimates remaining flight time rem_min to 3.62 V/cell loaded by fusing a 4S LiPo OCV(SoC)
     table, Coulomb discharged_mah (with online capacity refinement), and 120-pt sliding OCV slope
     once >= 60 s airborne.
   - Computes sag-adjusted maximum horizontal braking deceleration a_brake_max_ms2 from both
     voltage-floor surge headroom (3.50 V/cell floor) and actuator thrust margin (u_max = 0.82).

   Why defaults are what they are (validated on all 18 calibrated Dec 16-19 Kakute H7 ULogs):
     tau_f = 1.0 s         : attenuates 5 Hz ESC voltage ripple (>190 mV raw) by >3x with matched phase.
     tau_1 = 20.0 s        : matches observed post-landing relaxation (+130 mV between log37 ld+1s
                             15.52 V and log38 pre-arm 15.65 V) and R_takeoff - R_landing (~0.013 ohm).
     r0_init = 0.025 ohm   : median physical landing-step ohmic resistance is 0.0275 ohm across 18 flights.
     r1_init = 0.008 ohm   : slowly adapts toward 0.30 * R_0 clamped in [0.005, 0.015] ohm.
     i_std_gate = 3.0 A    : healthy filtered hover current std is 0.65-0.77 A; log17 raw ripple is 10.9 A.
     p_voc_takeoff = 0.08^2: absorbs initial 4.18->4.12 V/cell surface-charge knee without biasing R_0.

2. OnlineFlightPhysics (Specific-Force Wind Observer + Thrust Invariants + Early Motor Faults):
   - Specific thrust a_T = (g - a_z) / max(R_zd, 0.5) in NED (body FRD, thrust along -z_body).
   - Horizontal external specific force a_ext_ned = a_xy + a_T * R_z_xy + k_d * v_xy with
     k_d = 0.17 s^-1 (Tarot T810 rotor H-force drag). Static body-frame IMU mount / CG bias
     b_body is separated via a slow 30 s body-frame EMA, leaving world-fixed NED wind
     disturbance wind_acc_ned, wind_acc_norm (m/s^2), and apparent wind speed wind_est_ms (m/s).
   - Aerodynamic thrust invariant eta_aero = a_T / (mean(rpm^2) * 1e-6) (nominal 0.2684) and
     electrical thrust invariant eta_elec = a_T / (V * mean(u)) (nominal 1.4988), completely
     decoupling propulsion/payload health from LiPo voltage discharge.
   - PX4 X-quad motor/ESC health & early fault detector (CA_ROTOR0,1 KM=+0.05 CCW; CA_ROTOR2,3
     KM=-0.05 CW -> CCW-CW diagonal imbalance is |(u0+u1) - (u2+u3)| / 2 and similarly for RPM):
     tracks 2 s rolling u_spread, u_diag_imbalance, rpm_spread, esc_temp_spread_c, relative
     eta_aero drop, plus signed 10 s/15 s diagonal EMAs that cancel symmetric yaw turns while
     catching persistent asymmetric motor/prop degradation >= 20 s pre-crash (validated on log134
     with 0 false 'fault' alarms across all 18 healthy Dec 16-19 flights).

Usage (standalone Python import on Jetson or laptop):
    from flight_physics import OnlineBatteryModel, OnlineFlightPhysics
"""
from collections import deque
import math

import numpy as np

GRAVITY_M_S2 = 9.80665

# Nominal Tarot T810 thrust invariants (validated across 18 healthy Dec 16-19 Kakute H7 flights)
NOMINAL_ETA_AERO = 0.2684  # (m/s^2) / (mean(rpm^2) * 1e-6)
NOMINAL_ETA_ELEC = 1.4988  # (m/s^2) / (V * mean(u))
DEFAULT_ROTOR_DRAG_KD = 0.17  # s^-1, T810 rotor H-force drag coefficient

# Calibrated 4S LiPo resting OCV per cell (V) vs SoC (0..1)
_LIPO_SOC = np.array(
    [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00],
    dtype=np.float64,
)
_LIPO_OCV = np.array(
    [3.27, 3.55, 3.66, 3.70, 3.73, 3.76, 3.79, 3.83, 3.87, 3.92, 3.98, 4.06, 4.13, 4.20],
    dtype=np.float64,
)


def lipo_ocv_to_soc(v_cell):
    """Map resting per-cell LiPo OCV (V) to state of charge in [0.0, 1.0]."""
    if not math.isfinite(v_cell):
        return 0.0
    if v_cell <= float(_LIPO_OCV[0]):
        return 0.0
    if v_cell >= float(_LIPO_OCV[-1]):
        return 1.0
    return float(np.interp(v_cell, _LIPO_OCV, _LIPO_SOC))


def lipo_soc_to_ocv(soc):
    """Map state of charge in [0.0, 1.0] to resting per-cell LiPo OCV (V)."""
    if not math.isfinite(soc):
        return float(_LIPO_OCV[0])
    s = 0.0 if soc < 0.0 else (1.0 if soc > 1.0 else float(soc))
    return float(np.interp(s, _LIPO_SOC, _LIPO_OCV))


def _lipo_docv_dsoc(v_cell):
    """Local positive slope d(OCV_cell)/d(SoC) in V per unit SoC."""
    s = lipo_ocv_to_soc(v_cell)
    s0 = max(0.0, s - 0.02)
    s1 = min(1.0, s + 0.02)
    return (lipo_soc_to_ocv(s1) - lipo_soc_to_ocv(s0)) / max(s1 - s0, 1e-3)


def _clamp(val, lo, hi):
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _rot_from_quat(q):
    """Return (r02, r12, r22, yaw) of Body-FRD -> NED rotation from (q0, q1, q2, q3), or None if invalid."""
    try:
        if len(q) < 4:
            return None
        q0, q1, q2, q3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(q0) and math.isfinite(q1) and math.isfinite(q2) and math.isfinite(q3)):
        return None
    m = max(abs(q0), abs(q1), abs(q2), abs(q3))
    if m < 1e-9:
        return None
    # Scale by max abs component before squaring to prevent overflow (e.g., 1e200) or underflow
    q0 /= m
    q1 /= m
    q2 /= m
    q3 /= m
    n = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
    if n < 1e-9 or not math.isfinite(n):
        return None
    q0 /= n
    q1 /= n
    q2 /= n
    q3 /= n
    r00 = 1.0 - 2.0 * (q2 * q2 + q3 * q3)
    r02 = 2.0 * (q1 * q3 + q0 * q2)
    r10 = 2.0 * (q1 * q2 + q0 * q3)
    r12 = 2.0 * (q2 * q3 - q0 * q1)
    r22 = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
    yaw = math.atan2(r10, r00)
    return (r02, r12, r22, yaw)


def _rot_from_euler(roll, pitch, yaw):
    """Return (r02, r12, r22, yaw) from ZYX Euler angles (rad), or None if invalid."""
    try:
        r, p, y = float(roll), float(pitch), float(yaw)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(r) and math.isfinite(p) and math.isfinite(y)):
        return None
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    # 3rd column of R_z(yaw) * R_y(pitch) * R_x(roll)
    r02 = cy * sp * cr + sy * sr
    r12 = sy * sp * cr - cy * sr
    r22 = cp * cr
    return (r02, r12, r22, y)


class OnlineBatteryModel(object):
    """Matched-prefilter 1-RC Battery RLS + 4S LiPo OCV-SoC endurance & braking observer.

    Runs in O(1) time per step (< 0.02 ms/step in Python 3.6 + NumPy).
    """

    def __init__(
        self,
        n_cells=4,
        capacity_mah=3300.0,
        r0_init=0.025,
        r0_min=0.012,
        r0_max=0.150,
        r1_init=0.008,
        r1_min=0.005,
        r1_max=0.015,
        tau1_s=20.0,
        tau_filt_s=1.0,
        i_std_gate_a=3.0,
        v_cutoff_cell=3.62,
        v_floor_cell=3.50,
        max_brake_tilt_deg=30.0,
        eta_elec_nom=NOMINAL_ETA_ELEC,
    ):
        self.n_cells = max(1, int(n_cells))
        self.capacity_mah = float(capacity_mah) if (capacity_mah and capacity_mah >= 300.0) else 3300.0
        self.r0_min = max(0.0, float(r0_min))
        self.r0_max = max(self.r0_min, float(r0_max))
        self.r0_init = _clamp(float(r0_init), self.r0_min, self.r0_max)
        self.r1_min = max(0.0, float(r1_min))
        self.r1_max = max(self.r1_min, float(r1_max))
        self.r1_init = _clamp(float(r1_init), self.r1_min, self.r1_max)
        self.tau1_s = max(1.0, float(tau1_s))
        self.tau_filt_s = max(0.05, float(tau_filt_s))
        self.i_std_gate_a = max(0.2, float(i_std_gate_a))
        self.v_cutoff_cell = float(v_cutoff_cell)
        self.v_floor_cell = float(v_floor_cell)
        self.max_brake_tilt_deg = float(max_brake_tilt_deg)
        self.eta_elec_nom = float(eta_elec_nom)
        self.reset()

    def reset(self):
        self._t_prev = None
        self._v_f = None
        self._i_f = None
        self._v_rc = 0.0
        self._r1 = self.r1_init
        # State x = [V_oc, R_0]
        self._x0 = 0.0
        self._x1 = self.r0_init
        # 2x2 covariance stored as scalars for speed + zero allocs in Joseph-form update
        self._p00 = 0.25
        self._p01 = 0.0
        self._p11 = 0.008 * 0.008
        self._i_buf = deque(maxlen=200)
        self._i_f_std = 0.0
        self._was_loaded = False
        self._i_hov_ema = 20.0
        self._air_s = 0.0
        self._discharged_mah = 0.0
        self._mah0 = None
        self._soc0 = None
        # Bounded 120-pt (1 Hz) sliding window for direct centered OCV linear slope
        self._voc_hist = deque(maxlen=120)
        self._last_vh_t = None
        self._voc_slope_cached = None
        self._voc_slope_dirty = False
        self._rls_updates = 0
        self._n_samples = 0
        self._last_t = None

    def _push_i_buf(self, t, i_val):
        self._i_buf.append((t, i_val))
        while len(self._i_buf) > 2 and (t - self._i_buf[0][0]) > 2.0:
            self._i_buf.popleft()
        n = len(self._i_buf)
        if n >= 3:
            mean = sum(v for _, v in self._i_buf) / float(n)
            var = sum((v - mean) * (v - mean) for _, v in self._i_buf) / float(n)
            self._i_f_std = math.sqrt(max(0.0, var))
        else:
            self._i_f_std = 0.0

    def _push_voc_hist(self, t, v_cell_oc):
        if self._last_vh_t is not None and (t - self._last_vh_t) < 1.0:
            return
        self._last_vh_t = t
        self._voc_hist.append((t, v_cell_oc))
        self._voc_slope_dirty = True

    def _voc_slope_v_per_min(self):
        if not self._voc_slope_dirty:
            return self._voc_slope_cached
        self._voc_slope_dirty = False
        n = len(self._voc_hist)
        if n < 45:
            self._voc_slope_cached = None
            return None
        t0 = self._voc_hist[0][0]
        span = self._voc_hist[-1][0] - t0
        if span < 45.0:
            self._voc_slope_cached = None
            return None
        fn = float(n)
        t_mean = sum(ti - t0 for ti, _ in self._voc_hist) / fn
        v_mean = sum(vi for _, vi in self._voc_hist) / fn
        s_tt = 0.0
        s_tv = 0.0
        for ti, vi in self._voc_hist:
            dt_i = (ti - t0) - t_mean
            s_tt += dt_i * dt_i
            s_tv += dt_i * (vi - v_mean)
        if s_tt <= 1e-6 or not (math.isfinite(s_tt) and math.isfinite(s_tv)):
            self._voc_slope_cached = None
            return None
        self._voc_slope_cached = (s_tv / s_tt) * 60.0
        return self._voc_slope_cached

    def _joseph_update_2d(self, h0, h1, y, r_meas):
        p00, p01, p11 = self._p00, self._p01, self._p11
        ph0 = p00 * h0 + p01 * h1
        ph1 = p01 * h0 + p11 * h1
        s = h0 * ph0 + h1 * ph1 + r_meas
        if s <= 1e-12 or not math.isfinite(s):
            return
        k0 = ph0 / s
        k1 = ph1 / s
        innov = y - (h0 * self._x0 + h1 * self._x1)
        x1_raw = self._x1 + k1 * innov
        if not math.isfinite(x1_raw):
            return
        x1_clamped = _clamp(x1_raw, self.r0_min, self.r0_max)
        if x1_raw != x1_clamped:
            # R_0 hit clamp boundary: update V_oc consistently at clamped R_0 without shrinking P_11
            s0 = h0 * h0 * p00 + r_meas
            if s0 <= 1e-12 or not math.isfinite(s0):
                return
            k0_c = (p00 * h0) / s0
            innov_c = y - (h0 * self._x0 + h1 * x1_clamped)
            x0_new = self._x0 + k0_c * innov_c
            a00 = 1.0 - k0_c * h0
            np00 = a00 * a00 * p00 + r_meas * k0_c * k0_c
            np01 = a00 * p01
            np11 = p11
        else:
            x0_new = self._x0 + k0 * innov
            # Joseph form: P = (I - K H) P (I - K H)^T + K R K^T
            a00 = 1.0 - k0 * h0
            a01 = -k0 * h1
            a10 = -k1 * h0
            a11 = 1.0 - k1 * h1
            b00 = a00 * p00 + a01 * p01
            b01 = a00 * p01 + a01 * p11
            b10 = a10 * p00 + a11 * p01
            b11 = a10 * p01 + a11 * p11
            np00 = b00 * a00 + b01 * a01 + r_meas * k0 * k0
            np01 = b00 * a10 + b01 * a11 + r_meas * k0 * k1
            np11 = b10 * a10 + b11 * a11 + r_meas * k1 * k1
        if not (
            math.isfinite(x0_new)
            and math.isfinite(np00)
            and math.isfinite(np01)
            and math.isfinite(np11)
        ):
            return
        np00 = max(1e-9, np00)
        np11 = max(1e-10, np11)
        max_p01 = 0.999 * math.sqrt(np00 * np11)
        np01 = _clamp(np01, -max_p01, max_p01)
        self._x0 = x0_new
        self._x1 = x1_clamped
        self._p00 = np00
        self._p01 = np01
        self._p11 = np11

    def _joseph_update_voc_only(self, y, r_eff):
        # Update state 0 (V_oc) only with H = [1, 0], K = [k0, 0] in Joseph form
        p00, p01, p11 = self._p00, self._p01, self._p11
        s0 = p00 + r_eff
        if s0 <= 1e-12 or not math.isfinite(s0):
            return
        k0 = p00 / s0
        innov = y - (self._x0 - self._x1 * self._i_f)
        x0_new = self._x0 + k0 * innov
        a00 = 1.0 - k0
        np00 = a00 * a00 * p00 + r_eff * k0 * k0
        np01 = a00 * p01
        np11 = p11
        if not (
            math.isfinite(x0_new)
            and math.isfinite(np00)
            and math.isfinite(np01)
            and math.isfinite(np11)
        ):
            return
        np00 = max(1e-9, np00)
        np11 = max(1e-10, np11)
        max_p01 = 0.999 * math.sqrt(np00 * np11)
        np01 = _clamp(np01, -max_p01, max_p01)
        self._x0 = x0_new
        self._p00 = np00
        self._p01 = np01
        self._p11 = np11

    def step(self, t, voltage_v, current_a, discharged_mah=None, throttle_mean=None):
        """Process one battery measurement sample. Returns snapshot dict or None if rejected."""
        if not (math.isfinite(t) and math.isfinite(voltage_v) and math.isfinite(current_a)):
            return None
        v_raw = float(voltage_v)
        i_raw = float(current_a)
        v_lo = max(6.0, 1.5 * self.n_cells) if self.n_cells >= 3 else (1.5 * self.n_cells)
        v_hi = 6.0 * self.n_cells
        if v_raw <= v_lo or v_raw > v_hi or i_raw < 0.0 or i_raw > 120.0:
            return None
        t = float(t)

        dm_ok = (
            discharged_mah is not None
            and math.isfinite(discharged_mah)
            and 0.0 <= float(discharged_mah) <= 1.0e6
        )

        if self._t_prev is None:
            self._t_prev = t
            self._last_t = t
            self._v_f = v_raw
            self._i_f = i_raw
            self._v_rc = self._r1 * i_raw * 0.2 if i_raw > 5.0 else 0.0
            self._x0 = v_raw + self.r0_init * i_raw + self._v_rc
            self._x1 = self.r0_init
            self._was_loaded = (i_raw >= 8.0)
            self._push_i_buf(t, i_raw)
            if dm_ok:
                self._discharged_mah = float(discharged_mah)
                self._mah0 = float(discharged_mah)
            else:
                self._discharged_mah = 0.0
                self._mah0 = 0.0
            self._soc0 = lipo_ocv_to_soc(self._x0 / self.n_cells)
            self._n_samples = 1
            return self.snapshot(throttle_mean=throttle_mean)

        dt = t - self._t_prev
        if dt < -0.5:
            # Backward wall-clock jump (Jetson cold-boot / NTP rollback / FC reboot):
            # rebase timestamp and reset sliding windows so observer never freezes.
            self._t_prev = t
            self._last_t = t
            self._i_buf.clear()
            self._i_f_std = 0.0
            self._voc_hist.clear()
            self._last_vh_t = None
            self._voc_slope_cached = None
            self._voc_slope_dirty = False
            self._push_i_buf(t, i_raw)
            return self.snapshot(throttle_mean=throttle_mean)
        if dt <= 0.0:
            # Duplicate or tiny jitter (-0.5 <= dt <= 0.0): keep state untouched.
            return self.snapshot(throttle_mean=throttle_mean)
        if dt > 5.0:
            dt = 5.0
        self._t_prev = t
        self._last_t = t
        self._n_samples += 1

        # 1. Matched 1.0 s EMA prefiltering on BOTH V and I (zero relative phase lag)
        alpha_f = 1.0 - math.exp(-dt / self.tau_filt_s)
        self._v_f += alpha_f * (v_raw - self._v_f)
        self._i_f += alpha_f * (i_raw - self._i_f)

        # 2. Rolling 2.0 s current-noise gate
        self._push_i_buf(t, i_raw)

        # 3. Adaptive/bounded slow polarization R_1 & V_rc (tau_1 = 20 s)
        r1_target = _clamp(0.30 * self._x1, self.r1_min, self.r1_max)
        alpha_r1 = 1.0 - math.exp(-dt / 30.0)
        self._r1 += alpha_r1 * (r1_target - self._r1)
        alpha_rc = 1.0 - math.exp(-dt / self.tau1_s)
        self._v_rc += alpha_rc * (self._r1 * self._i_f - self._v_rc)

        # 4. Airborne time & steady hover current tracking
        is_loaded = (self._i_f >= 8.0)
        if is_loaded:
            self._air_s += dt
            alpha_h = 1.0 - math.exp(-dt / 10.0)
            if self._air_s <= dt + 1e-6:
                self._i_hov_ema = self._i_f
            else:
                self._i_hov_ema += alpha_h * (self._i_f - self._i_hov_ema)

        # 5. Coulomb discharge tracking
        if dm_ok:
            self._discharged_mah = float(discharged_mah)
        else:
            self._discharged_mah += (self._i_f * dt / 3.6)

        # 6. Physics-informed time update on [V_oc, R_0]
        if is_loaded and not self._was_loaded:
            # Allow upper-knee surface-charge OCV relaxation at takeoff without biasing R_0
            self._p00 = max(self._p00, 0.08 * 0.08)
        self._was_loaded = is_loaded

        dsoc = (self._i_f * dt / 3.6) / self.capacity_mah
        self._x0 -= 0.90 * self.n_cells * _lipo_docv_dsoc(self._x0 / self.n_cells) * dsoc
        i_ratio = self._i_f / 20.0
        self._p00 += (1.0e-6 + 3.0e-4 * i_ratio * i_ratio) * dt
        self._p11 += 1.0e-9 * dt

        # 7. Joseph-form measurement update: y = V_f + V_rc = V_oc - R_0 * I_f
        y = self._v_f + self._v_rc
        r_meas = 1.5e-3
        di_res = abs(i_raw - self._i_f)
        if is_loaded and self._i_f_std < self.i_std_gate_a and di_res < self.i_std_gate_a:
            self._joseph_update_2d(1.0, -self._i_f, y, r_meas)
            self._rls_updates += 1
        else:
            noise_a = max(self._i_f_std, di_res, 0.5)
            r_eff = r_meas + (self._x1 * noise_a) ** 2
            self._joseph_update_voc_only(y, r_eff)

        if is_loaded:
            self._push_voc_hist(t, self._x0 / self.n_cells)

        return self.snapshot(throttle_mean=throttle_mean)

    def _compute_rem_min(self):
        v_cell_oc = self._x0 / self.n_cells
        r_dc = self._x1 + self._r1
        i_hov = max(self._i_hov_ema, 10.0)
        v_cut_oc = self.v_cutoff_cell + (r_dc * i_hov) / self.n_cells
        soc_now = lipo_ocv_to_soc(v_cell_oc)
        soc_cut = lipo_ocv_to_soc(v_cut_oc)

        c_eff = self.capacity_mah
        dmah = max(0.0, self._discharged_mah - (self._mah0 if self._mah0 is not None else 0.0))
        dsoc_obs = (self._soc0 - soc_now) if self._soc0 is not None else 0.0
        if dmah >= 400.0 and dsoc_obs >= 0.14:
            c_obs = _clamp(dmah / dsoc_obs, 0.6 * self.capacity_mah, 1.3 * self.capacity_mah)
            w_c = min(0.6, (dsoc_obs - 0.14) / 0.30)
            c_eff = (1.0 - w_c) * self.capacity_mah + w_c * c_obs

        mah_per_min = i_hov * (1000.0 / 60.0)
        rem_ocv = max(0.0, (soc_now - soc_cut) * c_eff / max(mah_per_min, 1.0))

        rem_min = rem_ocv
        if self._air_s >= 60.0:
            sl_min = self._voc_slope_v_per_min()
            if sl_min is not None and sl_min < -0.015:
                rem_sl = max(0.0, (v_cell_oc - v_cut_oc) / (-sl_min))
                w_sl = _clamp((self._air_s - 60.0) / 120.0, 0.0, 0.35)
                rem_min = (1.0 - w_sl) * rem_ocv + w_sl * rem_sl
        return rem_min, soc_now

    def _compute_a_brake_max(self, throttle_mean=None):
        """Sag-adjusted max horizontal braking acceleration (m/s^2).

        Combines:
        1. Voltage-floor surge limit (prevents transient sag below v_floor_cell = 3.50 V/cell).
        2. Motor/actuator thrust headroom (u_max = 0.82 leaving 18% attitude control authority).
        3. Safe maximum braking tilt angle (default 30 deg -> g*tan(30 deg) = 5.66 m/s^2).
        """
        r0 = max(self._x1, self.r0_min, 1e-4)
        v_un1 = self._x0 - self._v_rc
        v_floor = self.n_cells * self.v_floor_cell
        i_hov = max(self._i_hov_ema, 12.0)
        v_hov = max(self._v_f if self._v_f is not None else (v_un1 - r0 * i_hov), 8.0)

        # 1. Voltage-margin surge power limit: P = V*I proportional to T^(3/2)
        i_max_v = max(0.0, (v_un1 - v_floor) / r0)
        p_ratio_v = (v_floor * i_max_v) / max(v_hov * i_hov, 50.0)
        k_t_v = (p_ratio_v ** (2.0 / 3.0)) if p_ratio_v > 0.0 else 0.0
        a_t_volt = GRAVITY_M_S2 * k_t_v

        # 2. Motor thrust headroom under sagged voltage
        u_max = 0.82
        if throttle_mean is not None and math.isfinite(throttle_mean) and throttle_mean > 0.15:
            u_hov = _clamp(float(throttle_mean), 0.20, 0.78)
            k_t_mot = u_max / u_hov
            a_t_mot = GRAVITY_M_S2 * k_t_mot
        else:
            v_peak = max(v_floor, v_un1 - r0 * min(i_max_v, 1.8 * i_hov))
            a_t_mot = self.eta_elec_nom * v_peak * u_max

        a_t_max = min(a_t_volt, a_t_mot)
        tilt_cap = GRAVITY_M_S2 * math.tan(math.radians(self.max_brake_tilt_deg))
        if a_t_max <= GRAVITY_M_S2:
            return 1.0  # minimum gentle braking floor
        a_brake = math.sqrt(max(0.0, a_t_max * a_t_max - GRAVITY_M_S2 * GRAVITY_M_S2))
        return _clamp(a_brake, 1.0, tilt_cap)

    def snapshot(self, throttle_mean=None):
        """Return current JSON-safe state dictionary."""
        if self._n_samples == 0:
            return {"valid": False, "n_samples": 0}
        voc = float(self._x0)
        r0 = float(self._x1)
        r1 = float(self._r1)
        r_dc = r0 + r1
        v_cell_oc = voc / self.n_cells
        v_un1 = voc - self._v_rc
        rem_min, soc_now = self._compute_rem_min()
        a_brake = self._compute_a_brake_max(throttle_mean=throttle_mean)
        return {
            "valid": True,
            "n_samples": self._n_samples,
            "rls_updates": self._rls_updates,
            "v_pack_f": float(self._v_f),
            "i_f": float(self._i_f),
            "i_f_std": float(self._i_f_std),
            "v_pack_oc": voc,
            "v_cell_oc": v_cell_oc,
            "v_pack_unloaded_1s": float(v_un1),
            "v_cell_unloaded_1s": float(v_un1 / self.n_cells),
            "v_rc": float(self._v_rc),
            "r_int_ohm": r0,
            "r_1_ohm": r1,
            "r_dc_ohm": r_dc,
            "r_int_per_cell_mohm": 1000.0 * r0 / self.n_cells,
            "soc_pct": 100.0 * soc_now,
            "discharged_mah": float(self._discharged_mah),
            "rem_min": float(rem_min),
            "a_brake_max_ms2": float(a_brake),
        }

    def analyze_arrays(self, t, voltage_v, current_a, discharged_mah=None, air_windows=None):
        """Batch-analyze time-ordered ULog battery arrays (resets internal state).

        If air_windows is provided [(a, b), ...], tracks airborne min_v_cell_oc and
        evaluates end-of-flight summary right before final landing (t <= air[-1][1] - 0.5 s)
        so estimates are strictly causal and unaffected by post-landing current drops.
        """
        self.reset()
        t_arr = np.asarray(t, dtype=np.float64).ravel()
        v_arr = np.asarray(voltage_v, dtype=np.float64).ravel()
        i_arr = np.asarray(current_a, dtype=np.float64).ravel()
        n = min(len(t_arr), len(v_arr), len(i_arr))
        if n < 2:
            return {"valid": False, "n_samples": 0}
        dm_arr = None
        if discharged_mah is not None:
            dm_a = np.asarray(discharged_mah, dtype=np.float64).ravel()
            if len(dm_a) >= n:
                dm_arr = dm_a

        ok_t = np.isfinite(t_arr[:n])
        if int(np.sum(ok_t)) < 2:
            return {"valid": False, "n_samples": 0}
        idx = np.where(ok_t)[0]
        order = idx[np.argsort(t_arr[idx], kind="mergesort")]

        t_end_cut = None
        if air_windows:
            t_end_cut = float(air_windows[-1][1]) - 0.5

        min_v_cell_oc = None
        min_v_cell_un1 = None
        last_air_snap = None
        last_snap = None

        for k in order:
            tk = float(t_arr[k])
            if t_end_cut is not None and tk > t_end_cut:
                break
            dmk = float(dm_arr[k]) if dm_arr is not None else None
            st = self.step(tk, float(v_arr[k]), float(i_arr[k]), discharged_mah=dmk)
            if st is None or not st.get("valid"):
                continue
            last_snap = st
            in_air = True
            if air_windows:
                in_air = any(a <= tk <= b for a, b in air_windows)
            if in_air:
                last_air_snap = st
                vco = st["v_cell_oc"]
                vcu = st["v_cell_unloaded_1s"]
                if min_v_cell_oc is None or vco < min_v_cell_oc:
                    min_v_cell_oc = vco
                if min_v_cell_un1 is None or vcu < min_v_cell_un1:
                    min_v_cell_un1 = vcu

        snap = last_air_snap if last_air_snap is not None else last_snap
        if snap is None:
            return {"valid": False, "n_samples": 0}
        res = dict(snap)
        res["min_v_cell_oc"] = float(min_v_cell_oc) if min_v_cell_oc is not None else res["v_cell_oc"]
        res["min_v_cell_unloaded_1s"] = (
            float(min_v_cell_un1) if min_v_cell_un1 is not None else res["v_cell_unloaded_1s"]
        )
        return res


class OnlineFlightPhysics(object):
    """Specific-force wind observer, voltage/RPM-decoupled thrust invariants, and early motor fault monitor.

    PX4 X-quad motor numbering (verified from CA_ROTOR0..3_KM in Kakute H7 ULogs):
      u[0] (FR, +1, +1) & u[1] (RL, -1, -1): KM = +0.05 (CCW)
      u[2] (FL, +1, -1) & u[3] (RR, -1, +1): KM = -0.05 (CW)
      CW-CCW diagonal imbalance = |(u0 + u1) - (u2 + u3)| / 2.

    Runs in O(1) time per step (< 0.02 ms/step in Python 3.6 + NumPy).
    """

    def __init__(
        self,
        k_d=DEFAULT_ROTOR_DRAG_KD,
        c_q=0.015,
        tau_bias_s=30.0,
        tau_wind_s=1.5,
        tau_eta_s=2.0,
        tau_spread_s=2.0,
        eta_aero_nom=NOMINAL_ETA_AERO,
        eta_elec_nom=NOMINAL_ETA_ELEC,
        rpm_diag15_warn=580.0,
        rpm_diag15_fault=640.0,
        rpm_spread10_fault=850.0,
        rpm_spread2_warn=1100.0,
        u_spread2_warn=0.14,
        u_spread2_fault=0.25,
        u_diag10_warn=0.08,
        u_diag10_fault=0.12,
        esc_temp_spread_warn_c=22.0,
        esc_temp_spread_fault_c=30.0,
        eta_drop_warn_pct=-8.0,
        eta_drop_fault_pct=-15.0,
        esc_edt_suspect=False,
    ):
        self.k_d = float(k_d)
        self.c_q = float(c_q)
        self.tau_bias_s = max(2.0, float(tau_bias_s))
        self.tau_wind_s = max(0.1, float(tau_wind_s))
        self.tau_eta_s = max(0.2, float(tau_eta_s))
        self.tau_spread_s = max(0.2, float(tau_spread_s))
        self.eta_aero_nom = float(eta_aero_nom)
        self.eta_elec_nom = float(eta_elec_nom)
        self.rpm_diag15_warn = float(rpm_diag15_warn)
        self.rpm_diag15_fault = float(rpm_diag15_fault)
        self.rpm_spread10_fault = float(rpm_spread10_fault)
        self.rpm_spread2_warn = float(rpm_spread2_warn)
        self.u_spread2_warn = float(u_spread2_warn)
        self.u_spread2_fault = float(u_spread2_fault)
        self.u_diag10_warn = float(u_diag10_warn)
        self.u_diag10_fault = float(u_diag10_fault)
        self.esc_temp_spread_warn_c = float(esc_temp_spread_warn_c)
        self.esc_temp_spread_fault_c = float(esc_temp_spread_fault_c)
        self.eta_drop_warn_pct = float(eta_drop_warn_pct)
        self.eta_drop_fault_pct = float(eta_drop_fault_pct)
        self.esc_edt_suspect = bool(esc_edt_suspect)
        self.reset()

    def reset(self):
        self._t_prev = None
        self._n_samples = 0
        self._air_s = 0.0
        # Wind observer states
        self._b_bx = 0.0
        self._b_by = 0.0
        self._wind_n = 0.0
        self._wind_e = 0.0
        self._wind_init = False
        self._a_t = GRAVITY_M_S2
        # Thrust invariants
        self._eta_aero = None
        self._eta_aero_ref = None
        self._eta_ref_n = 0
        self._eta_ref_sum = 0.0
        self._eta_elec = None
        self._eta_drop_warn_s = 0.0
        self._eta_drop_fault_s = 0.0
        # Motor & ESC rolling trackers
        self._u_spread_2s = 0.0
        self._u_diag_2s = 0.0
        self._u_diag_signed_10s = 0.0
        self._u_init = False
        self._rpm_spread_2s = None
        self._rpm_spread_10s = None
        self._rpm_diag_signed_15s = None
        self._esc_temp_spread_c = None
        self._esc_temp_last_t = None
        # Health state
        self._health_level = "ok"
        self._health_reasons = []
        self._first_warn_t = None
        self._first_fault_t = None
        self._worst_level = "ok"
        self._worst_reasons = []

    def _wind_speed_from_acc(self, a_norm):
        # Solve k_d * v + c_q * v^2 = a_norm for v >= 0
        if a_norm <= 0.0 or not math.isfinite(a_norm):
            return 0.0
        if self.c_q <= 1e-9:
            return a_norm / max(self.k_d, 1e-6)
        disc = self.k_d * self.k_d + 4.0 * self.c_q * a_norm
        return (-self.k_d + math.sqrt(max(0.0, disc))) / (2.0 * self.c_q)

    def step(
        self,
        t,
        vel_ned,
        acc_ned,
        u,
        quat=None,
        euler_rpy=None,
        rpm=None,
        esc_temp_c=None,
        v_bat=None,
    ):
        """Process one synchronized flight-physics sample in O(1) time."""
        try:
            t = float(t)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(t):
            return None
        if quat is not None:
            rot = _rot_from_quat(quat)
        elif euler_rpy is not None:
            try:
                if len(euler_rpy) < 3:
                    return None
                rot = _rot_from_euler(euler_rpy[0], euler_rpy[1], euler_rpy[2])
            except (TypeError, ValueError, IndexError):
                return None
        else:
            return None
        if rot is None:
            return None
        r02, r12, r22, yaw = rot

        try:
            if len(vel_ned) < 3 or len(acc_ned) < 3:
                return None
            vn, ve, vd = float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2])
            an, ae, ad = float(acc_ned[0]), float(acc_ned[1]), float(acc_ned[2])
        except (TypeError, ValueError, IndexError):
            return None
        if not (
            math.isfinite(vn) and math.isfinite(ve) and math.isfinite(vd)
            and math.isfinite(an) and math.isfinite(ae) and math.isfinite(ad)
        ):
            return None
        if (
            abs(vn) > 500.0 or abs(ve) > 500.0 or abs(vd) > 500.0
            or abs(an) > 1000.0 or abs(ae) > 1000.0 or abs(ad) > 1000.0
        ):
            return None

        try:
            if len(u) < 4:
                return None
            u0, u1, u2, u3 = float(u[0]), float(u[1]), float(u[2]), float(u[3])
        except (TypeError, ValueError, IndexError):
            return None
        if not (math.isfinite(u0) and math.isfinite(u1) and math.isfinite(u2) and math.isfinite(u3)):
            return None
        if not (
            -0.5 <= u0 <= 2.0 and -0.5 <= u1 <= 2.0
            and -0.5 <= u2 <= 2.0 and -0.5 <= u3 <= 2.0
        ):
            return None

        if self._t_prev is None:
            first_sample = True
            dt = 0.0
            self._t_prev = t
        else:
            first_sample = False
            dt = t - self._t_prev
            if dt < -0.5:
                # Backward wall-clock jump (Jetson cold-boot / NTP rollback / FC reboot):
                # rebase clock cleanly and clear stale ESC temp timestamp without freezing.
                self._t_prev = t
                self._esc_temp_last_t = None
                self._esc_temp_spread_c = None
                return self.snapshot()
            if dt <= 0.0:
                # Duplicate or tiny jitter (-0.5 <= dt <= 0.0): ignore without wiping rolling EMAs.
                return self.snapshot()
            if dt > 2.0:
                dt = 2.0
            self._t_prev = t
        self._n_samples += 1

        u_mean = 0.25 * (u0 + u1 + u2 + u3)
        airborne_load = (u_mean > 0.25)
        if airborne_load and dt > 0.0:
            self._air_s += dt

        # 1. Specific thrust & horizontal external specific force (NED)
        a_t = (GRAVITY_M_S2 - ad) / max(r22, 0.5)
        self._a_t = a_t
        a_ext_n = an + a_t * r02 + self.k_d * vn
        a_ext_e = ae + a_t * r12 + self.k_d * ve

        # Rotate into heading-aligned body frame to separate static mount/CG bias b_body
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        a_ext_bx = cy * a_ext_n + sy * a_ext_e
        a_ext_by = -sy * a_ext_n + cy * a_ext_e
        if airborne_load and dt > 0.0 and r22 > 0.90 and (an * an + ae * ae) < 4.0:
            alpha_b = 1.0 - math.exp(-dt / self.tau_bias_s)
            self._b_bx += alpha_b * (a_ext_bx - self._b_bx)
            self._b_by += alpha_b * (a_ext_by - self._b_by)

        # World-fixed wind acceleration = a_ext_ned - R_yaw * b_body
        # Strictly gated on airborne_load so sitting on a sloped pad never pre-charges fake wind.
        bias_n = cy * self._b_bx - sy * self._b_by
        bias_e = sy * self._b_bx + cy * self._b_by
        wn_raw = a_ext_n - bias_n
        we_raw = a_ext_e - bias_e
        if airborne_load:
            if not self._wind_init and first_sample:
                self._wind_n = wn_raw
                self._wind_e = we_raw
                self._wind_init = True
            elif dt > 0.0:
                alpha_w = 1.0 - math.exp(-dt / self.tau_wind_s)
                self._wind_n += alpha_w * (wn_raw - self._wind_n)
                self._wind_e += alpha_w * (we_raw - self._wind_e)
                self._wind_init = True
        else:
            if u_mean <= 0.05:
                self._wind_n = 0.0
                self._wind_e = 0.0
                self._wind_init = False
            elif dt > 0.0:
                decay = math.exp(-dt / self.tau_wind_s)
                self._wind_n *= decay
                self._wind_e *= decay

        # 2. Electrical thrust invariant eta_elec = a_T / (V * mean(u))
        # Gate out takeoff ground effect (first 3 s airborne) and rapid vertical maneuvers
        steady_thrust = (
            airborne_load
            and (self._air_s >= 3.0)
            and (r22 > 0.88)
            and (6.5 < a_t < 13.5)
            and (abs(vd) < 0.8)
            and (abs(ad) < 2.0)
        )
        if steady_thrust and v_bat is not None:
            try:
                vb_f = float(v_bat)
            except (TypeError, ValueError):
                vb_f = float("nan")
            if math.isfinite(vb_f) and 8.0 < vb_f <= 100.0:
                eta_e_inst = a_t / (vb_f * u_mean)
                if 0.3 < eta_e_inst < 4.0:
                    if self._eta_elec is None:
                        self._eta_elec = eta_e_inst
                    elif dt > 0.0:
                        alpha_e = 1.0 - math.exp(-dt / self.tau_eta_s)
                        self._eta_elec += alpha_e * (eta_e_inst - self._eta_elec)

        # 3. Aerodynamic thrust invariant eta_aero = a_T / (mean(rpm^2) * 1e-6)
        rpm_valid = False
        r0 = r1 = r2 = r3 = 0.0
        if rpm is not None:
            try:
                if len(rpm) >= 4:
                    r0, r1, r2, r3 = float(rpm[0]), float(rpm[1]), float(rpm[2]), float(rpm[3])
                    if (
                        math.isfinite(r0) and math.isfinite(r1)
                        and math.isfinite(r2) and math.isfinite(r3)
                        and 0.0 <= r0 <= 60000.0 and 0.0 <= r1 <= 60000.0
                        and 0.0 <= r2 <= 60000.0 and 0.0 <= r3 <= 60000.0
                        and max(r0, r1, r2, r3) > 500.0
                    ):
                        rpm_valid = True
            except (TypeError, ValueError, IndexError):
                rpm_valid = False
        if rpm_valid:
            r2_mean = 0.25 * (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) * 1e-6
            if steady_thrust and r2_mean > 5.0 and min(r0, r1, r2, r3) > 500.0:
                eta_a_inst = a_t / r2_mean
                if 0.05 < eta_a_inst < 1.0:
                    if self._eta_aero is None:
                        self._eta_aero = eta_a_inst
                    elif dt > 0.0:
                        alpha_a = 1.0 - math.exp(-dt / self.tau_eta_s)
                        self._eta_aero += alpha_a * (eta_a_inst - self._eta_aero)
                    # Learn clean out-of-ground-effect hover baseline during 5..25 s airborne
                    if (
                        5.0 <= self._air_s <= 25.0
                        and r22 > 0.96
                        and abs(vd) < 0.35
                        and abs(ad) < 1.0
                    ):
                        self._eta_ref_sum += self._eta_aero
                        self._eta_ref_n += 1
                        ref_avg = self._eta_ref_sum / self._eta_ref_n
                        self._eta_aero_ref = _clamp(
                            ref_avg, 0.85 * self.eta_aero_nom, 1.15 * self.eta_aero_nom
                        )

        # 4. Motor throttle spread & CW-CCW diagonal imbalance
        u_spread = max(u0, u1, u2, u3) - min(u0, u1, u2, u3)
        u_diag_signed = 0.5 * ((u0 + u1) - (u2 + u3))
        u_diag = abs(u_diag_signed)
        if airborne_load:
            if not self._u_init:
                self._u_spread_2s = u_spread
                self._u_diag_2s = u_diag
                self._u_diag_signed_10s = u_diag_signed
                self._u_init = True
            elif dt > 0.0:
                a2 = 1.0 - math.exp(-dt / self.tau_spread_s)
                a10 = 1.0 - math.exp(-dt / 10.0)
                self._u_spread_2s += a2 * (u_spread - self._u_spread_2s)
                self._u_diag_2s += a2 * (u_diag - self._u_diag_2s)
                self._u_diag_signed_10s += a10 * (u_diag_signed - self._u_diag_signed_10s)

        # 5. ESC RPM spread & CW-CCW diagonal RPM imbalance
        if airborne_load and rpm_valid:
            rpm_spread = max(r0, r1, r2, r3) - min(r0, r1, r2, r3)
            rpm_diag_signed = 0.5 * ((r0 + r1) - (r2 + r3))
            if self._rpm_spread_2s is None:
                self._rpm_spread_2s = rpm_spread
                self._rpm_spread_10s = rpm_spread
                self._rpm_diag_signed_15s = rpm_diag_signed
            elif dt > 0.0:
                a2 = 1.0 - math.exp(-dt / self.tau_spread_s)
                a10 = 1.0 - math.exp(-dt / 10.0)
                a15 = 1.0 - math.exp(-dt / 15.0)
                self._rpm_spread_2s += a2 * (rpm_spread - self._rpm_spread_2s)
                self._rpm_spread_10s += a10 * (rpm_spread - self._rpm_spread_10s)
                self._rpm_diag_signed_15s += a15 * (rpm_diag_signed - self._rpm_diag_signed_15s)

        # 6. ESC temperature spread (enforce physical [-40, 200] C range, ignore <= 0 C / < 5 C
        #    offline telemetry dropouts and AM32 EDT ADC drift, and expire stale readings > 3.0 s)
        got_valid_temp = False
        if airborne_load and esc_temp_c is not None and not self.esc_edt_suspect:
            try:
                if len(esc_temp_c) >= 4:
                    ts_4 = [float(esc_temp_c[i]) for i in range(4)]
                else:
                    ts_4 = None
            except (TypeError, ValueError, IndexError):
                ts_4 = None
            if ts_4 is not None and all(math.isfinite(x) and 5.0 <= x <= 200.0 for x in ts_4):
                self._esc_temp_spread_c = max(ts_4) - min(ts_4)
                self._esc_temp_last_t = t
                got_valid_temp = True
        if not got_valid_temp and self._esc_temp_last_t is not None:
            if (t - self._esc_temp_last_t) > 3.0 or (t < self._esc_temp_last_t):
                self._esc_temp_spread_c = None
                self._esc_temp_last_t = None

        # 7. Early motor/ESC fault evaluation (only once >= 2 s airborne so takeoff transients settle)
        reasons_fault = []
        reasons_warn = []
        eta_drop_pct = None
        if self._eta_aero is not None:
            ref = self._eta_aero_ref if self._eta_aero_ref is not None else self.eta_aero_nom
            eta_drop_pct = 100.0 * (self._eta_aero - ref) / max(ref, 1e-6)
            if airborne_load and dt > 0.0:
                if eta_drop_pct <= self.eta_drop_fault_pct:
                    self._eta_drop_fault_s += dt
                else:
                    self._eta_drop_fault_s = max(0.0, self._eta_drop_fault_s - 2.0 * dt)
                if eta_drop_pct <= self.eta_drop_warn_pct:
                    self._eta_drop_warn_s += dt
                else:
                    self._eta_drop_warn_s = max(0.0, self._eta_drop_warn_s - 2.0 * dt)

        if airborne_load and self._air_s >= 2.0:
            # Asymmetric motor saturation / large throttle spread
            if self._u_spread_2s >= self.u_spread2_fault:
                reasons_fault.append("u_spread_2s=%.3f>=%.2f" % (self._u_spread_2s, self.u_spread2_fault))
            elif self._u_spread_2s >= self.u_spread2_warn:
                reasons_warn.append("u_spread_2s=%.3f>=%.2f" % (self._u_spread_2s, self.u_spread2_warn))

            # Persistent CW-CCW throttle diagonal imbalance
            abs_ud10 = abs(self._u_diag_signed_10s)
            if self._air_s >= 8.0:
                if abs_ud10 >= self.u_diag10_fault:
                    reasons_fault.append("u_diag_10s=%.3f>=%.2f" % (abs_ud10, self.u_diag10_fault))
                elif abs_ud10 >= self.u_diag10_warn:
                    reasons_warn.append("u_diag_10s=%.3f>=%.2f" % (abs_ud10, self.u_diag10_warn))

            # Persistent CW-CCW RPM diagonal imbalance & RPM spread (catches log134 >= 20 s pre-crash!)
            if self._rpm_diag_signed_15s is not None and self._air_s >= 8.0:
                abs_rd15 = abs(self._rpm_diag_signed_15s)
                if abs_rd15 >= self.rpm_diag15_fault:
                    reasons_fault.append("rpm_diag_15s=%.0f>=%.0f" % (abs_rd15, self.rpm_diag15_fault))
                elif abs_rd15 >= self.rpm_diag15_warn:
                    reasons_warn.append("rpm_diag_15s=%.0f>=%.0f" % (abs_rd15, self.rpm_diag15_warn))

            if self._rpm_spread_10s is not None and self._air_s >= 8.0:
                if self._rpm_spread_10s >= self.rpm_spread10_fault:
                    reasons_fault.append("rpm_spread_10s=%.0f>=%.0f" % (self._rpm_spread_10s, self.rpm_spread10_fault))
            if self._rpm_spread_2s is not None and self._rpm_spread_2s >= self.rpm_spread2_warn:
                reasons_warn.append("rpm_spread_2s=%.0f>=%.0f" % (self._rpm_spread_2s, self.rpm_spread2_warn))

            # ESC thermal imbalance
            if self._esc_temp_spread_c is not None:
                if self._esc_temp_spread_c >= self.esc_temp_spread_fault_c:
                    reasons_fault.append("esc_temp_spread=%.1fC>=%.0fC" % (
                        self._esc_temp_spread_c, self.esc_temp_spread_fault_c))
                elif self._esc_temp_spread_c >= self.esc_temp_spread_warn_c:
                    reasons_warn.append("esc_temp_spread=%.1fC>=%.0fC" % (
                        self._esc_temp_spread_c, self.esc_temp_spread_warn_c))

            # Sustained thrust-efficiency drop (prop damage / overload)
            if self._eta_drop_fault_s >= 3.0 and eta_drop_pct is not None:
                reasons_fault.append("eta_aero_drop=%.1f%%" % eta_drop_pct)
            elif self._eta_drop_warn_s >= 3.0 and eta_drop_pct is not None:
                reasons_warn.append("eta_aero_drop=%.1f%%" % eta_drop_pct)

        if reasons_fault:
            self._health_level = "fault"
            self._health_reasons = reasons_fault + reasons_warn
            if self._first_fault_t is None:
                self._first_fault_t = t
            if self._worst_level != "fault":
                self._worst_level = "fault"
                self._worst_reasons = list(self._health_reasons)
        elif reasons_warn:
            self._health_level = "warn"
            self._health_reasons = reasons_warn
            if self._first_warn_t is None:
                self._first_warn_t = t
            if self._worst_level == "ok":
                self._worst_level = "warn"
                self._worst_reasons = list(reasons_warn)
        else:
            self._health_level = "ok"
            self._health_reasons = []

        return self.snapshot()

    def snapshot(self):
        """Return current JSON-safe state dictionary."""
        if self._n_samples == 0:
            return {"valid": False, "n_samples": 0, "health_level": "ok", "health_reasons": []}
        w_norm = math.hypot(self._wind_n, self._wind_e)
        eta_drop = None
        if self._eta_aero is not None:
            ref = self._eta_aero_ref if self._eta_aero_ref is not None else self.eta_aero_nom
            eta_drop = 100.0 * (self._eta_aero - ref) / max(ref, 1e-6)
        return {
            "valid": True,
            "n_samples": self._n_samples,
            "a_T_ms2": float(self._a_t),
            "b_body_ms2": [float(self._b_bx), float(self._b_by)],
            "wind_acc_ned": [float(self._wind_n), float(self._wind_e)],
            "wind_acc_norm": float(w_norm),
            "wind_est_ms": float(self._wind_speed_from_acc(w_norm)),
            "eta_aero": float(self._eta_aero) if self._eta_aero is not None else None,
            "eta_aero_drop_pct": float(eta_drop) if eta_drop is not None else None,
            "eta_elec": float(self._eta_elec) if self._eta_elec is not None else None,
            "u_spread_2s": float(self._u_spread_2s),
            "u_diag_imbalance_2s": float(self._u_diag_2s),
            "u_diag_signed_10s": float(self._u_diag_signed_10s),
            "rpm_spread_2s": float(self._rpm_spread_2s) if self._rpm_spread_2s is not None else None,
            "rpm_spread_10s": float(self._rpm_spread_10s) if self._rpm_spread_10s is not None else None,
            "rpm_diag_signed_15s": (
                float(self._rpm_diag_signed_15s) if self._rpm_diag_signed_15s is not None else None
            ),
            "esc_temp_spread_c": (
                float(self._esc_temp_spread_c) if self._esc_temp_spread_c is not None else None
            ),
            "health_level": self._health_level,
            "health_reasons": list(self._health_reasons),
            "first_warn_t_s": self._first_warn_t,
            "first_fault_t_s": self._first_fault_t,
        }

    def analyze_arrays(
        self,
        t,
        quat,
        vel_ned,
        acc_ned,
        u,
        rpm=None,
        esc_temp_c=None,
        v_bat=None,
        air_windows=None,
    ):
        """Batch-analyze synchronized arrays (shapes: t=(N,), quat=(4,N), vel=(3,N), acc=(3,N), u=(4,N)).

        Optional: rpm=(4,N), esc_temp_c=(4,N), v_bat=(N,).
        Returns flight summary dict with medians, p90s, IQR, worst health level, and first fault timestamp.
        """
        self.reset()
        t_arr = np.asarray(t, dtype=np.float64).ravel()
        n = len(t_arr)
        if n < 5:
            return {"valid": False, "n_samples": 0}

        q_arr = np.asarray(quat, dtype=np.float64)
        v_arr = np.asarray(vel_ned, dtype=np.float64)
        a_arr = np.asarray(acc_ned, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64)
        if (
            q_arr.ndim != 2 or v_arr.ndim != 2 or a_arr.ndim != 2 or u_arr.ndim != 2
            or q_arr.shape[0] != 4 or v_arr.shape[0] != 3 or a_arr.shape[0] != 3 or u_arr.shape[0] != 4
        ):
            return {"valid": False, "n_samples": 0}
        n = min(n, q_arr.shape[1], v_arr.shape[1], a_arr.shape[1], u_arr.shape[1])
        r_arr = np.asarray(rpm, dtype=np.float64) if rpm is not None else None
        if r_arr is not None and (r_arr.ndim != 2 or r_arr.shape[0] != 4 or r_arr.shape[1] < n):
            r_arr = None
        tc_arr = np.asarray(esc_temp_c, dtype=np.float64) if esc_temp_c is not None else None
        if tc_arr is not None and (tc_arr.ndim != 2 or tc_arr.shape[0] != 4 or tc_arr.shape[1] < n):
            tc_arr = None
        vb_arr = np.asarray(v_bat, dtype=np.float64).ravel() if v_bat is not None else None
        if vb_arr is not None and len(vb_arr) < n:
            vb_arr = None

        ok_t = np.isfinite(t_arr[:n])
        if int(np.sum(ok_t)) < 5:
            return {"valid": False, "n_samples": 0}
        idx = np.where(ok_t)[0]
        order = idx[np.argsort(t_arr[idx], kind="mergesort")]

        eta_a_list = []
        eta_e_list = []
        wind_acc_list = []
        wind_est_list = []
        u_spr_list = []
        u_diag_list = []
        rpm_spr_list = []
        temp_spr_list = []

        for k in order:
            tk = float(t_arr[k])
            if air_windows and not any(a <= tk <= b for a, b in air_windows):
                continue
            rk = (r_arr[0, k], r_arr[1, k], r_arr[2, k], r_arr[3, k]) if r_arr is not None else None
            tck = (tc_arr[0, k], tc_arr[1, k], tc_arr[2, k], tc_arr[3, k]) if tc_arr is not None else None
            vbk = float(vb_arr[k]) if vb_arr is not None else None
            st = self.step(
                tk,
                vel_ned=(v_arr[0, k], v_arr[1, k], v_arr[2, k]),
                acc_ned=(a_arr[0, k], a_arr[1, k], a_arr[2, k]),
                u=(u_arr[0, k], u_arr[1, k], u_arr[2, k], u_arr[3, k]),
                quat=(q_arr[0, k], q_arr[1, k], q_arr[2, k], q_arr[3, k]),
                rpm=rk,
                esc_temp_c=tck,
                v_bat=vbk,
            )
            if st is None or not st.get("valid"):
                continue
            if self._air_s >= 2.0:
                wind_acc_list.append(st["wind_acc_norm"])
                wind_est_list.append(st["wind_est_ms"])
                u_spr_list.append(st["u_spread_2s"])
                u_diag_list.append(st["u_diag_imbalance_2s"])
                if st["eta_aero"] is not None:
                    eta_a_list.append(st["eta_aero"])
                if st["eta_elec"] is not None:
                    eta_e_list.append(st["eta_elec"])
                if st["rpm_spread_2s"] is not None:
                    rpm_spr_list.append(st["rpm_spread_2s"])
                if st["esc_temp_spread_c"] is not None:
                    temp_spr_list.append(st["esc_temp_spread_c"])

        if not wind_acc_list:
            return {"valid": False, "n_samples": self._n_samples}

        out = {
            "valid": True,
            "n_samples": self._n_samples,
            "eta_aero": float(np.median(eta_a_list)) if eta_a_list else None,
            "eta_aero_iqr_pct": (
                float(100.0 * (np.percentile(eta_a_list, 75) - np.percentile(eta_a_list, 25)) / max(float(np.median(eta_a_list)), 1e-6))
                if len(eta_a_list) >= 4 else None
            ),
            "eta_elec": float(np.median(eta_e_list)) if eta_e_list else None,
            "wind_acc_p50": float(np.percentile(wind_acc_list, 50)),
            "wind_acc_p90": float(np.percentile(wind_acc_list, 90)),
            "wind_est_p90_ms": float(np.percentile(wind_est_list, 90)),
            "b_body_ms2": [float(self._b_bx), float(self._b_by)],
            "motor_u_spread_p90": float(np.percentile(u_spr_list, 90)),
            "motor_diag_imbalance_p90": float(np.percentile(u_diag_list, 90)),
            "rpm_spread_p90": float(np.percentile(rpm_spr_list, 90)) if rpm_spr_list else None,
            "esc_temp_spread_c": float(np.percentile(temp_spr_list, 90)) if temp_spr_list else None,
            "esc_temp_spread_max_c": float(np.max(temp_spr_list)) if temp_spr_list else None,
            "health_level": self._worst_level,
            "health_reasons": list(self._worst_reasons),
            "first_warn_t_s": self._first_warn_t,
            "first_fault_t_s": self._first_fault_t,
        }
        return out
