#!/usr/bin/env python3
"""Wave-4 SOTA R&D A/B Benchmark: Optical-Flow Aliasing Rejection, Statistical FDI,
Specular-Immune / Gyro-Derotated Optical Flow, PX4 v1.18 EKF2 & OpenVINS Front-End Analysis.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_fusion_faults.py
  PYTHONDONTWRITEBYTECODE=1 python3 real/laptop/rd_sota_fusion_faults.py --json-out /dev/shm/tmp/sota_fusion.json

Strictly read-only on all production files and data_bench/. Runs single-threaded
(OPENBLAS_NUM_THREADS=1, cv2.setNumThreads(1)) so CPU/latency benchmarks reflect
Jetson Nano single-core execution accurately (calibrated NANO_FACTOR = 7.0x).

Suites:
  1. Statistical Fault Detection & Isolation (FDI) for Wind Gusts vs Optical-Flow Aliasing:
     A/B benchmarks Production F=ma threshold vs:
       - Page-Hinkley Sequential Change Detector (Basseville & Nikiforov 1993)
       - 2D Directional Vector CUSUM with Physics Attribution (Basseville & Nikiforov 1993)
       - Multi-Scale Windowed GLRT with Shared-Wind Nuisance Parameter (Willsky & Jones 1976)
       - 3-Mode Bayesian IMM Estimator (M0 Nominal+Wind, M1 EKF/OF Poison, M2 VIO Runaway;
         Blom & Bar-Shalom IEEE TAC 1988; Cork & Walker 2007; Gomaa et al. IROS 2019)
     Evaluated across:
       (a) 16-case hard synthetic Wind/Drag/Alias/Stealth-Pull ROC suite,
       (b) real log25 MTF-01 aliasing flight (vio_live.log + ULog), and
       (c) all 11 real Kakute H7 flight ULogs (log13..140, 10 clean + 1 poisoned).

  2. Specular-Highlight-Immune & Gyro-Derotated Optical Flow (belly_flow / belly_vel):
     A/B benchmarks Production belly_flow.Tracker (KLT + NCC + RANSAC) vs:
       - SpecMask_FB_IRLS (Dynamic Specular Mask + CLAHE + Kalal 2010 FB-KLT + MAD-IRLS)
       - GyroDerot_SpecKLT (Equidistant 150-deg Gyro-Predicted KLT Prior + SpecMask + FB)
       - Masked_PhaseCorr (Foroosh 2002 Subpixel Phase Correlation + Specular Inpaint + Gyro)
       - Hybrid_SpecKLT_Phase (GyroDerot_SpecKLT with Masked_PhaseCorr low-corner fallback)
     Evaluated on:
       (a) 7-scenario synthetic polished white floor / moving ceiling glare / 60-110 deg/s yaw matrix,
       (b) real Tarot T810 belly camera flight video (data_bench/belly/flight_20261212/*.mkv), and
       (c) real log27 +353 deg yaw-turn belly_vel replay (49/191 live blinks).

  3. PX4 v1.18 EKF2 EV+OF Analytical Fusion Gain & Innovation-Gate Model:
     Quantifies Kalman velocity gain split K_OF/(K_OF+K_EV), chi2 test ratios on real log25
     MTF-01 aliasing (+0.37..+1.12 m/s), dual-IMU vibration trade-off, and EKF2_DRAG_CTRL SNR.

  4. OpenVINS Embedded Jetson Nano Front-End Micro-Benchmark (Low-Texture / Glare / Fast Yaw):
     Measures FAST corner explosion, KLT track survival across 0.5x AE steps & 50-80 deg/s yaw
     blur, and CPU ms/pair across Raw+CLAHE(10) vs ToneMapper+NONE vs ToneMapper+GyroSeed+FB.
"""
import argparse
import collections
import csv
import gc
import json
import math
import os
import re
import resource
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import cv2
cv2.setNumThreads(1)
import numpy as np
from pyulog import ULog

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))
sys.path.insert(0, os.path.join(ROOT, "real", "laptop"))

import belly_flow as bf_mod  # noqa: E402
import belly_vel as bv_mod  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import rd_estimator_bench as rdeb  # noqa: E402
import replay_multi_flight_audit as rma  # noqa: E402
import rs_ir_pub as rs_mod  # noqa: E402

NANO_FACTOR = 7.0  # Calibrated Cortex-A57 single-core multiplier vs laptop x86


def _p(rel):
    return os.path.join(ROOT, rel)


def _r(val, nd=3):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    return round(float(val), nd)


def _proc_vmhwm_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# =============================================================================
# SUITE 1: SOTA STATISTICAL FDI (PAGE-HINKLEY / VECTOR CUSUM / GLRT / 3-MODE IMM)
# =============================================================================


class _BaseFDISupervisor(ps.PositionSupervisor):
    """Base harness that preserves exact PositionSupervisor kinematics/buffers and
    computes clean 2D F=ma physics residual vectors (r_ekf, r_vio, v_diff) on a short
    configurable innovation window so all 4 SOTA FDI detectors run on identical inputs."""

    def __init__(self, fdi_mode="prod", **kwargs):
        super().__init__(**kwargs)
        self.fdi_mode = fdi_mode
        self._fdi_last_t = None
        self._fdi_cpu_us = []
        # Page-Hinkley state
        self._ph_u = 0.0
        self._ph_min = 0.0
        self._ph_active = False
        # 2D Directional Vector CUSUM state
        self._vc_gx = 0.0
        self._vc_gy = 0.0
        self._vc_active = False
        # Multi-scale Windowed GLRT ring buffer: (t, rex, rey, rvx, rvy, dt_s)
        self._glrt_win = collections.deque(maxlen=60)
        self._glrt_active = False
        # 3-Mode Bayesian IMM state: modes = [M0_nom_wind, M1_ekf_poison, M2_vio_runaway]
        self._imm_mu = [0.98, 0.01, 0.01]
        # Mode-conditioned 2D state estimates + scalar isotropic variances:
        #   w_hat: shared unmodeled wind acceleration (m/s^2)
        #   b_of:  EKF velocity bias offset (m/s) in M1
        #   b_vio: VIO velocity bias offset (m/s) in M2
        self._imm_w = [0.0, 0.0]
        self._imm_Pw = 0.25
        self._imm_bof = [0.0, 0.0]
        self._imm_Pof = 0.09
        self._imm_bvio = [0.0, 0.0]
        self._imm_Pvio = 0.09
        self._imm_active = False
        self.imm_m2_events = 0
        self._imm_m2_prev = False

    def _compute_2d_residuals(self, stamp, vx_n, vy_e, ek, win_s=1.0):
        """Return lag-free 2D F=ma physics residual vectors (rex, rey, rvx, rvy, dvx_diff, dvy_diff, span).
        Crucial timing insight: EKF residual r_E is evaluated right up to `stamp` (eliminating the ~90 ms
        vio_vel_tmid midpoint lag that otherwise lets drift wipe vio_vel_hist 1 frame before poison peak!),
        while VIO velocity is propagated forward over [t_v_now, stamp] via tilt F=ma for lag-free v_diff."""
        if ek is None or vx_n is None or vy_e is None or len(self.vio_vel_hist) < 2:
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
        # Evaluate EKF F=ma residual up to CURRENT `stamp` (zero 90 ms midpoint delay!)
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
        # Exact time-aligned velocity discrepancy at t_v_now (avoids spurious step-gust tilt extrapolation
        # on 3 m/s^2 wind steps while keeping r_E lag-free at stamp!)
        ek_mid = self.ekf_at(t_v_now)
        if ek_mid is not None:
            dvx_diff = ek_mid[3] - vx_n
            dvy_diff = ek_mid[4] - vy_e
        else:
            dvx_diff = ek[3] - vx_n
            dvy_diff = ek[4] - vy_e
        return (rex, rey, rvx, rvy, dvx_diff, dvy_diff, span_e)

    def _fdi_reset_all(self):
        self._ph_u = 0.0
        self._ph_min = 0.0
        self._ph_active = False
        self._vc_gx = 0.0
        self._vc_gy = 0.0
        self._vc_active = False
        self._glrt_win.clear()
        self._glrt_active = False
        self._imm_mu = [0.98, 0.01, 0.01]
        self._imm_w = [0.0, 0.0]
        self._imm_Pw = 0.25
        self._imm_bof = [0.0, 0.0]
        self._imm_Pof = 0.09
        self._imm_bvio = [0.0, 0.0]
        self._imm_Pvio = 0.09
        self._imm_active = False
        self._imm_m2_prev = False

    def _step_page_hinkley(self, dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span):
        """Page-Hinkley sequential change detector (Basseville & Nikiforov 1993) on
        physics-attributed asymmetric EKF-minus-VIO residual excess (1.0 s window)."""
        ep = math.hypot(rex, rey)
        vp = math.hypot(rvx, rvy)
        vd = math.hypot(dvx_d, dvy_d)
        # Differential residual vector delta_r = r_E - r_V cancels shared wind gusts!
        drx, dry = rex - rvx, rey - rvy
        dr = math.hypot(drx, dry)
        align = (rex * drx + rey * dry) / max(ep * dr, 1e-6) if (ep > 1e-4 and dr > 1e-4) else 0.0
        # Require VIO itself to be physics-consistent (blocks VIO runaways & noisy VIO)
        if vp > 0.25 and ep < 2.2 * vp:
            align = 0.0
        inv_s = 1.0 / max(span, 0.25)
        excess = max(0.0, (ep - max(vp, 0.02) - 0.045) * inv_s) * max(0.0, align)
        v_gate = min(1.0, max(0.0, (vd - 0.07) / 0.10))
        x_k = excess * v_gate
        if self._ph_active and vp <= 0.22 and vd >= 0.20:
            x_k = max(x_k, 0.35)
        nu = 0.045  # allowable mean drift (m/s^2) — sits below 0.095 m/s^2 stealth OF pull!
        if x_k <= 0.015 and not (self._ph_active and vd >= 0.18):
            self._ph_u *= math.exp(-dt / 0.65)
            self._ph_min = min(self._ph_min, self._ph_u)
            if self._ph_u - self._ph_min < 0.03:
                self._ph_u = self._ph_min = 0.0
                self._ph_active = False
        else:
            self._ph_u += (x_k - nu) * dt
            if self._ph_u < self._ph_min:
                self._ph_min = self._ph_u
            if (self._ph_u - self._ph_min) > 0.085 and vd >= 0.11:
                self._ph_active = True
            elif self._ph_active and (self._ph_u - self._ph_min) < 0.03 and vd < 0.16:
                self._ph_active = False
        return self._ph_active

    def _step_vector_cusum(self, dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span):
        """2D Directional Vector CUSUM (Basseville & Nikiforov 1993, Sec. 7.2) on the
        wind-invariant differential acceleration (r_E - r_V)/span weighted by physics attribution."""
        ep2 = rex * rex + rey * rey
        vp2 = rvx * rvx + rvy * rvy
        vd = math.hypot(dvx_d, dvy_d)
        # Physics attribution weight in [0, 1]: 1 when EKF violates F=ma & VIO obeys; 0 on wind gusts or VIO runaway!
        w_attr = max(0.0, min(1.0, (ep2 - 1.35 * vp2) / (ep2 + vp2 + 0.004)))
        vp = math.sqrt(vp2)
        if vp > 0.26 and ep2 < 2.5 * vp2:
            w_attr = 0.0
        # Wind-invariant fault acceleration vector (m/s^2): shared wind w cancels identically in r_E - r_V!
        inv_s = 1.0 / max(span, 0.25)
        afx = (rex - rvx) * inv_s * w_attr
        afy = (rey - rvy) * inv_s * w_attr
        af_mag = math.hypot(afx, afy)
        k_drift = 0.055  # deadzone below 0.095 m/s^2 stealth OF pull; 2D vector cancels zero-mean vibration!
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
        # Direction-consistency check: vector CUSUM must agree with current velocity gap (v_ekf - v_vio)!
        cos_dir = ((self._vc_gx * dvx_d + self._vc_gy * dvy_d) / max(g_norm * vd, 1e-6)) if (g_norm > 1e-4 and vd > 1e-4) else 0.0
        if g_norm >= 0.085 and vd >= 0.11 and cos_dir > 0.35:
            self._vc_active = True
        elif self._vc_active:
            if vp <= 0.24 and vd >= 0.20:
                self._vc_active = True
            elif g_norm < 0.04 and vd < 0.16:
                self._vc_active = False
        return self._vc_active

    def _step_windowed_glrt(self, stamp, dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span):
        """Multi-Scale Windowed GLRT (Willsky & Jones 1976; Basseville & Nikiforov 1993)
        explicitly testing H1 (EKF fault + small wind) vs max(H0 shared wind, H2 VIO fault)
        across L in {0.45 s, 1.0 s, 2.2 s}."""
        inv_s = 1.0 / max(span, 0.25)
        self._glrt_win.append((stamp, rex * inv_s, rey * inv_s, rvx * inv_s, rvy * inv_s, dvx_d, dvy_d))
        while self._glrt_win and (stamp - self._glrt_win[0][0]) > 2.4:
            self._glrt_win.popleft()
        sig_e2 = 0.15 * 0.15   # nominal 1-sigma accel residual std (m/s^2)
        sig_v2 = 0.15 * 0.15
        sig_d2 = 0.11 * 0.11   # nominal v_ekf - v_vio std (m/s)
        max_llr = -1e9
        vd = math.hypot(dvx_d, dvy_d)
        vp = math.hypot(rvx, rvy)
        for L_s, thr_penalty in ((0.45, 0.0), (1.0, 1.2), (2.2, 2.4)):
            n = 0
            s_ex = s_ey = s_vx = s_vy = s_dx = s_dy = 0.0
            for w_row in reversed(self._glrt_win):
                if stamp - w_row[0] > L_s:
                    break
                s_ex += w_row[1]
                s_ey += w_row[2]
                s_vx += w_row[3]
                s_vy += w_row[4]
                s_dx += w_row[5]
                s_dy += w_row[6]
                n += 1
            if n < 3:
                continue
            inv_n = 1.0 / n
            mex, mey = s_ex * inv_n, s_ey * inv_n
            mvx, mvy = s_vx * inv_n, s_vy * inv_n
            mdx, mdy = s_dx * inv_n, s_dy * inv_n
            wx0, wy0 = 0.5 * (mex + mvx), 0.5 * (mey + mvy)
            c_h0 = n * (
                ((mex - wx0) ** 2 + (mey - wy0) ** 2) / sig_e2
                + ((mvx - wx0) ** 2 + (mvy - wy0) ** 2) / sig_v2
                + (mdx * mdx + mdy * mdy) / sig_d2
            )
            c_h1 = n * (
                (mvx * mvx + mvy * mvy) / sig_v2
            ) + 4.5
            c_h2 = n * (
                (mex * mex + mey * mey) / sig_e2
            ) + 4.5
            dof_scale = min(1.0, (L_s / 0.25) / max(n, 1))
            llr_1_vs_02 = 0.5 * dof_scale * (min(c_h0, c_h2) - c_h1) - thr_penalty
            if llr_1_vs_02 > max_llr:
                max_llr = llr_1_vs_02
        if max_llr > 3.2 and vd >= 0.11 and vp <= 0.26:
            self._glrt_active = True
        elif self._glrt_active:
            if vp <= 0.24 and vd >= 0.20:
                self._glrt_active = True
            elif max_llr < 0.6 and vd < 0.16:
                self._glrt_active = False
        return self._glrt_active

    def _step_imm_3mode(self, dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span):
        """3-Mode Bayesian Interacting Multiple Model (IMM) Estimator
        (Blom & Bar-Shalom IEEE TAC 1988; Cork & Walker 2007; Gomaa et al. IROS 2019):
          M0: Nominal flight + shared unknown wind acceleration w_hat (2D)
          M1: EKF/OF poisoned with velocity fault b_of (2D), VIO tracks w_hat
          M2: VIO runaway with velocity fault b_vio (2D), EKF tracks w_hat
        Unifies wind-gust invariance, VIO-runaway rejection, fast step + stealth-ramp
        detection, and natural sustained-fault latching in ~15 us/tick."""
        dt = max(0.02, min(0.25, dt))
        inv_s = 1.0 / max(span, 0.25)
        ae_x, ae_y = rex * inv_s, rey * inv_s
        av_x, av_y = rvx * inv_s, rvy * inv_s

        P = (
            (0.975, 0.0125, 0.0125),
            (0.035, 0.960,  0.005),
            (0.035, 0.005,  0.960),
        )
        mu = self._imm_mu
        c_bar = [
            P[0][0] * mu[0] + P[1][0] * mu[1] + P[2][0] * mu[2],
            P[0][1] * mu[0] + P[1][1] * mu[1] + P[2][1] * mu[2],
            P[0][2] * mu[0] + P[1][2] * mu[1] + P[2][2] * mu[2],
        ]

        Pw_pred = min(1.5, self._imm_Pw + 0.55 * dt)
        R_a = 0.16 * 0.16    # nominal accel residual variance per axis (m/s^2)^2
        R_d0 = 0.085 * 0.085 # nominal velocity gap variance (m/s)^2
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

        # M1 (EKF/OF Poisoned): VIO observes shared wind w (tight R_a); EKF has fault acceleration & velocity bias b_of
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
        # Penalize M1 when VIO does not beat EKF on F=ma OR velocity discrepancy is negligible
        ep_a = math.hypot(ae_x - self._imm_w[0], ae_y - self._imm_w[1])
        vp_a = math.hypot(av_x - self._imm_w[0], av_y - self._imm_w[1])
        m1_pen = (1.4 if vd < 0.09 else 0.0) + (1.8 if (vp_a > ep_a and not self._imm_active) else 0.0)
        nll1 = (
            beta * (math.log(S_v1) + 0.5 * (nu_v1_x ** 2 + nu_v1_y ** 2) / S_v1)
            + beta * (math.log(S_e1) + 0.5 * (nu_e1_x ** 2 + nu_e1_y ** 2) / S_e1)
            + 0.45 * (math.log(S_of) + 0.5 * (nu_of_x ** 2 + nu_of_y ** 2) / S_of)
            + m1_pen
        )

        # M2 (VIO Runaway): EKF observes shared wind w (tight R_a); VIO has fault acceleration & velocity bias b_vio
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
        self._imm_mu = [m / s_mu for m in mu_new]

        if self._imm_mu[0] > 0.50:
            self._imm_w = w0_new
            self._imm_Pw = Pw0_new
        else:
            self._imm_Pw = min(1.5, self._imm_Pw + 0.05 * dt)
        if self._imm_mu[1] > 0.20:
            self._imm_bof, self._imm_Pof = bof_new, Pof_new
        else:
            d0 = math.exp(-dt / 0.35)
            self._imm_bof = [self._imm_bof[0] * d0, self._imm_bof[1] * d0]
            self._imm_Pof = 0.09
        if self._imm_mu[2] > 0.20:
            self._imm_bvio, self._imm_Pvio = bvio_new, Pvio_new
        else:
            d0 = math.exp(-dt / 0.35)
            self._imm_bvio = [self._imm_bvio[0] * d0, self._imm_bvio[1] * d0]
            self._imm_Pvio = 0.09

        m2_now = (self._imm_mu[2] > 0.80)
        if m2_now and not self._imm_m2_prev:
            self.imm_m2_events += 1
        self._imm_m2_prev = m2_now

        if self._imm_mu[1] >= 0.80 and vd >= 0.11:
            self._imm_active = True
        elif self._imm_active and (self._imm_mu[1] <= 0.25 and vd < 0.16):
            self._imm_active = False
        return self._imm_active

    def _check_ekf_poison(self, stamp, vx_n, vy_e, ek, px=None, py=None):
        if self.fdi_mode == "prod":
            t0 = time.perf_counter()
            out = super()._check_ekf_poison(stamp, vx_n, vy_e, ek, px=px, py=py)
            self._fdi_cpu_us.append((time.perf_counter() - t0) * 1e6)
            return out

        t0 = time.perf_counter()
        self._update_tilt_bias(stamp, vx_n, vy_e, ek)
        if self._fdi_last_t is not None and stamp < self._fdi_last_t - 0.5:
            self._fdi_reset_all()
            self._fdi_last_t = None
        dt = (stamp - self._fdi_last_t) if self._fdi_last_t is not None else 0.05
        self._fdi_last_t = stamp
        if dt <= 0.0 or dt > 1.0:
            dt = 0.05

        r2d = self._compute_2d_residuals(stamp, vx_n, vy_e, ek, win_s=1.0)
        if r2d is None:
            r2d = self._compute_2d_residuals(stamp, vx_n, vy_e, ek, win_s=0.45)
        ep = vp = None
        alarm = False
        if r2d is not None:
            rex, rey, rvx, rvy, dvx_d, dvy_d, span = r2d
            ep = math.hypot(rex, rey)
            vp = math.hypot(rvx, rvy)
            self.last_ekf_phys_err = ep
            self.last_vio_phys_err = vp
            if self.fdi_mode == "page_hinkley":
                alarm = self._step_page_hinkley(dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span)
            elif self.fdi_mode == "vector_cusum":
                alarm = self._step_vector_cusum(dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span)
            elif self.fdi_mode == "windowed_glrt":
                alarm = self._step_windowed_glrt(stamp, dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span)
            elif self.fdi_mode == "imm_3mode":
                alarm = self._step_imm_3mode(dt, rex, rey, rvx, rvy, dvx_d, dvy_d, span)
            if alarm:
                already = (stamp < self.ekf_vel_suspect_until)
                if not already:
                    self.ekf_poison_events += 1
                self.ekf_vel_suspect_until = max(self.ekf_vel_suspect_until, stamp + 1.5)
                self._early_of_t = max(self._early_of_t, stamp)
                self._ekf_recover_since = None
        # Smooth exit once detector clears AND velocity/pos gap has drained
        if not alarm and stamp < self.ekf_vel_suspect_until and ek is not None and vx_n is not None:
            vd_now = math.hypot(vx_n - ek[3], vy_e - ek[4])
            pos_gap = math.hypot(px - ek[0], py - ek[1]) if (px is not None and py is not None) else 0.0
            if vd_now < 0.20 and pos_gap <= 0.12:
                if self._ekf_recover_since is None:
                    self._ekf_recover_since = stamp
                elif stamp - self._ekf_recover_since >= 0.4:
                    self.ekf_vel_suspect_until = -1e18
                    self._ekf_recover_since = None
            else:
                self._ekf_recover_since = None
        susp_now = (stamp < self.ekf_vel_suspect_until)
        if self._was_ekf_suspect and not susp_now:
            self.vio_xwin.clear()
            self._early_of_t = -1e18
        self._was_ekf_suspect = susp_now
        self._fdi_cpu_us.append((time.perf_counter() - t0) * 1e6)
        return susp_now, ep, vp


EXT_SYNTH_CASES = list(rdeb.SYNTH_CASES) + [
    ("N8_gust_3mps2_noisy", False),
    ("P9_mode1_stealth_0p095", True),
]


def _run_fdi_synth_case(case_name, fdi_mode):
    if case_name in dict(rdeb.SYNTH_CASES):
        return rdeb._run_synth_case(case_name, _BaseFDISupervisor, fdi_mode=fdi_mode)
    sup = _BaseFDISupervisor(allow_lidar=False, allow_vio=True, fdi_mode=fdi_mode)
    rng = np.random.default_rng(77)
    dt, t_end = 0.05, 18.0
    ex = ey = evx = evy = vx_v = vy_v = x_v = y_v = 0.0
    reanc0 = pois_ticks = vel_ok = 0
    first_pois_t = alias_t0 = None
    for i in range(int(round(t_end / dt))):
        t = i * dt
        roll = pitch = 0.0
        if case_name == "N8_gust_3mps2_noisy":
            # Sudden 3.0 m/s^2 step wind gust (t=6..8 s) + realistic IMU/VIO noise: BOTH EKF & VIO track true motion!
            if 6.0 <= t <= 8.0:
                pitch = -math.atan(3.0 / 9.81)  # ~17 deg wind lean while holding position!
            evx = float(rng.normal(0.0, 0.03))
            evy = float(rng.normal(0.0, 0.03))
            vx_v = evx + float(rng.normal(0.0, 0.02))
            vy_v = evy + float(rng.normal(0.0, 0.02))
        elif case_name == "P9_mode1_stealth_0p095":
            # Exact Mode-1 stealth OF pull: true drone hovers (VIO=0), EKF ramps gently at +0.095 m/s^2 to 0.24 m/s!
            alias_t0 = 6.0
            vx_v = vy_v = evy = 0.0
            evx = min(0.24, 0.095 * (t - 6.0)) if t >= 6.0 else 0.0
        ex += evx * dt
        ey += evy * dt
        x_v += vx_v * dt
        y_v += vy_v * dt
        q = ps.quat_from_rpy_wxyz(roll, pitch, 0.0)
        sup.on_ekf_att(t, q)
        sup.on_ekf_lpos(t, ex, ey, -1.2, evx, evy, 0.0, hagl=1.2, hagl_valid=True, xy_valid=True)
        if alias_t0 is not None and abs(t - alias_t0) < 0.025:
            reanc0 = sup.vio_reanchors
        sup.on_vio_pose(t, (x_v, y_v, -1.2), (q[1], q[2], q[3], q[0]), [0.01] * 36, t, prealigned_ned=True)
        if t < sup.ekf_vel_suspect_until:
            pois_ticks += 1
            if first_pois_t is None:
                first_pois_t = t
        if alias_t0 is not None and t >= alias_t0 + 0.5 and sup.vio_velocity(t) is not None:
            vel_ok += 1
    onset = round(first_pois_t - alias_t0, 2) if (first_pois_t is not None and alias_t0 is not None) else None
    post_reanc = (sup.vio_reanchors - reanc0) if alias_t0 is not None else sup.vio_reanchors
    return {"ev": int(sup.ekf_poison_events), "susp": pois_ticks, "onset_s": onset,
            "reanc": int(post_reanc), "vel_ok": vel_ok, "m2_ev": int(sup.imm_m2_events)}


def _replay_log25_vio_live(modes):
    """Canonical real log25 MTF-01 aliasing flight replay using raw OpenVINS poses from
    data_bench/fclog/fc_20261216_4/vio_live.log + ULog (exact rma._audit_log25_deep protocol,
    poison window t=114.5..121.5 s)."""
    ulog_p = _p("data_bench/fclog/fc_20261216_4/log25_20000101_070206.ulg")
    vlog_p = _p("data_bench/fclog/fc_20261216_4/vio_live.log")
    if not (os.path.exists(ulog_p) and os.path.exists(vlog_p)):
        return {}
    D25 = rdeb._load_ulog_min("data_bench/fclog/fc_20261216_4/log25_20000101_070206.ulg",
                              ["vehicle_local_position", "vehicle_attitude"])
    att, lp = D25[("vehicle_attitude", 0)], D25[("vehicle_local_position", 0)]
    t_att, t_lp = att["timestamp"] * 1e-6, lp["timestamp"] * 1e-6
    q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
    with open(vlog_p, errors="ignore") as f:
        raw = f.read()
    ov_pat = re.compile(
        r"q_GtoI\s*=\s*([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)"
        r"\s*\|\s*p_IinG\s*=\s*([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)"
    )
    sup_pat = re.compile(r"pos_supervisor: sent (\d+) in 5 s \|[^\n]*?EKF ([+-]\d+\.\d+) ([+-]\d+\.\d+) \| reanc=(\d+)")
    sups = [(m.start(), float(m.group(2)), float(m.group(3)), int(m.group(4))) for m in sup_pat.finditer(raw)]
    ovs = [(m.start(), tuple(float(m.group(i)) for i in range(1, 5)), tuple(float(m.group(i)) for i in range(5, 8)))
           for m in ov_pat.finditer(raw)]
    t0_rep = 56.76
    ov_stream = []
    for k in range(4, min(14, len(sups))):
        p0, p1 = sups[k - 1][0], sups[k][0]
        t0, t1 = t0_rep + 5.0 * (k - 1), t0_rep + 5.0 * k
        chunk = [o for o in ovs if p0 <= o[0] < p1]
        for j, (_, q_gtoi, p_iing) in enumerate(chunk):
            ov_stream.append((t0 + (j + 0.5) / len(chunk) * (t1 - t0), p_iing, q_gtoi))

    out = {}
    for m in modes:
        sup = _BaseFDISupervisor(rate_hz=10.0, allow_lidar=False, allow_vio=True, fdi_mode=m)
        ia = il = iov = 0
        t_tick = 72.0
        n_win = vio_ok = hold_n = vel_ok = pois_why = drift_win = 0
        re_before = None
        first_susp = None
        while t_tick <= 121.5:
            while ia < len(t_att) and t_att[ia] <= t_tick:
                sup.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                ia += 1
            while il < len(t_lp) and t_lp[il] <= t_tick:
                sup.on_ekf_lpos(
                    float(t_lp[il]), float(lp["x"][il]), float(lp["y"][il]), float(lp["z"][il]),
                    float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                    hagl=float(lp["dist_bottom"][il]), hagl_valid=bool(lp["dist_bottom_valid"][il] > 0),
                    xy_valid=bool(lp["xy_valid"][il] > 0),
                    xy_rst=int(lp["xy_reset_counter"][il]),
                    vxy_rst=int(lp["vxy_reset_counter"][il]),
                    hdg_rst=int(lp["heading_reset_counter"][il]),
                )
                il += 1
            while iov < len(ov_stream) and ov_stream[iov][0] <= t_tick:
                tj, p_iing, q_xyzw = ov_stream[iov]
                sup.on_features("msckf", 18, tj)
                sup.on_vio_pose(tj - 0.14, p_iing, q_xyzw, None, tj, prealigned_ned=False)
                vs = sup.vio_state
                if vs and 114.5 <= tj <= 121.5:
                    w = str(vs.get("why", ""))
                    if w.startswith("ekf_pois"):
                        pois_why += 1
                    elif w.startswith("drift"):
                        drift_win += 1
                    if tj < sup.ekf_vel_suspect_until and first_susp is None:
                        first_susp = tj
                iov += 1
            if t_tick >= 114.5 and re_before is None:
                re_before = sup.reanchors
            out_s = sup.step(t_tick)
            bv = sup.vio_velocity(t_tick)
            if 114.5 <= t_tick <= 121.5:
                n_win += 1
                if out_s and out_s["source"] == "vio":
                    vio_ok += 1
                elif out_s and out_s["source"] == "holdover":
                    hold_n += 1
                if bv is not None:
                    vel_ok += 1
            t_tick += 0.1
        out[m] = {
            "vio_ticks": vio_ok, "win_ticks": n_win, "holdover_ticks": hold_n,
            "ev_vel_ticks": vel_ok, "reanchors": int(sup.reanchors - (re_before or 0)),
            "ekf_poison_events": int(sup.ekf_poison_events),
            "pois_why": pois_why, "drift_rej": drift_win,
            "first_susp_t": _r(first_susp, 2),
        }
    del D25
    return out


def run_suite1_fdi():
    """Suite 1: A/B comparison of Production vs 4 SOTA FDI detectors on 16 synthetic cases + all 11 real flights."""
    modes = ("prod", "page_hinkley", "vector_cusum", "windowed_glrt", "imm_3mode")
    synth_summary = {}
    synth_detail = {m: {} for m in modes}

    for m in modes:
        fp = tp = clean_tp = tot_reanc = 0
        onsets = []
        stealth_onset = None
        for cname, is_pos in EXT_SYNTH_CASES:
            res = _run_fdi_synth_case(cname, m)
            synth_detail[m][cname] = res
            if not is_pos:
                if res["ev"] > 0:
                    fp += 1
            else:
                if res["ev"] > 0:
                    tp += 1
                if res["ev"] > 0 and res["reanc"] == 0:
                    clean_tp += 1
                tot_reanc += res["reanc"]
                if res["onset_s"] is not None:
                    onsets.append(res["onset_s"])
                if cname == "P9_mode1_stealth_0p095":
                    stealth_onset = res["onset_s"]
        synth_summary[m] = {
            "fp": fp, "neg": 8, "tp": tp, "pos": 8,
            "clean_0reanc_tp": clean_tp, "tot_pos_reanc": tot_reanc,
            "med_onset_s": _r(float(np.median(onsets)) if onsets else None, 2),
            "stealth_onset_s": stealth_onset,
            "vio_runaway_m2_ev": synth_detail[m]["N4_vio_runaway"].get("m2_ev", 0),
        }

    # Single-pass ULog loading across all 11 real Kakute H7 flights
    topics_need = ["vehicle_local_position", "vehicle_attitude", "vehicle_angular_velocity",
                   "vehicle_visual_odometry", "vehicle_land_detected"]
    real_flights = {m: {} for m in modes}
    cpu_us = {m: [] for m in modes}
    for name, rel, _meta in rma.FLIGHTS:
        D = rdeb._load_ulog_min(rel, topics_need)
        lp, att, av = D[("vehicle_local_position", 0)], D[("vehicle_attitude", 0)], D[("vehicle_angular_velocity", 0)]
        vo = D.get(("vehicle_visual_odometry", 0))
        if vo is None:
            continue
        t_lp, t_att, t_vo = lp["timestamp"] * 1e-6, att["timestamp"] * 1e-6, vo["timestamp"] * 1e-6
        air_wins = rma._airborne_windows(D, float(t_lp[-1]))
        evs = rdeb._fast_gyro_events(att, av)
        q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
        vo_q = vo["quality"] if "quality" in vo else None
        for m in modes:
            sup = _BaseFDISupervisor(allow_lidar=False, allow_vio=True, fdi_mode=m)
            ia = ig = iv = ev_air = susp_air = air_vo = 0
            for k in range(len(t_lp)):
                tk = float(t_lp[k])
                while ia < len(t_att) and float(t_att[ia]) <= tk:
                    sup.on_ekf_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                    ia += 1
                while ig < len(evs) and evs[ig][0] <= tk:
                    sup.on_ekf_gyro(evs[ig][0], evs[ig][1], evs[ig][2])
                    ig += 1
                sup.on_ekf_lpos(tk, float(lp["x"][k]), float(lp["y"][k]), float(lp["z"][k]),
                                float(lp["vx"][k]), float(lp["vy"][k]), float(lp["vz"][k]),
                                hagl=float(lp["dist_bottom"][k]), hagl_valid=bool(lp["dist_bottom_valid"][k]),
                                xy_valid=bool(lp["xy_valid"][k]))
                while iv < len(t_vo) and float(t_vo[iv]) <= tk:
                    tv = float(t_vo[iv])
                    qv = (float(vo["q[1]"][iv]), float(vo["q[2]"][iv]), float(vo["q[3]"][iv]), float(vo["q[0]"][iv]))
                    pv = (float(vo["position[0]"][iv]), float(vo["position[1]"][iv]), float(vo["position[2]"][iv]))
                    eq = int(vo_q[iv]) if vo_q is not None else None
                    old_ev = sup.ekf_poison_events
                    sup.on_vio_pose(tv, pv, qv, [0.01] * 36, tv, prealigned_ned=True, ext_quality=eq)
                    if rma._in_wins(tv, air_wins):
                        air_vo += 1
                        if sup.ekf_poison_events > old_ev:
                            ev_air += 1
                        if tv < sup.ekf_vel_suspect_until:
                            susp_air += 1
                    iv += 1
            real_flights[m][name] = {
                "air_vo": air_vo, "ev": ev_air, "susp": susp_air,
                "reanc": int(sup.vio_reanchors), "m2_ev": int(sup.imm_m2_events),
            }
            if name in ("log25", "log26", "log27"):
                cpu_us[m].extend(sup._fdi_cpu_us)
        del D
    gc.collect()

    # Aggregate 10 clean (non-OF-poisoned) flights vs log25 (the real MTF-01 aliasing flight)
    clean_names = [n for n in real_flights["prod"] if n != "log25"]
    real_summary = {}
    for m in modes:
        c_ev = sum(real_flights[m][n]["ev"] for n in clean_names)
        c_susp = sum(real_flights[m][n]["susp"] for n in clean_names)
        c_flights_fp = sum(1 for n in clean_names if real_flights[m][n]["ev"] > 0)
        l25 = real_flights[m].get("log25", {})
        c_us = np.asarray(cpu_us[m], dtype=float)
        med_us = float(np.median(c_us)) if len(c_us) else 0.0
        p95_us = float(np.percentile(c_us, 95)) if len(c_us) else 0.0
        # 15 Hz OpenVINS callback rate -> Nano core % = med_us * 1e-3 * 7.0 * 15 / 10
        real_summary[m] = {
            "clean10_fp_flights": c_flights_fp,
            "clean10_fp_events": c_ev,
            "clean10_fp_susp_ticks": c_susp,
            "log25_ev": l25.get("ev", 0),
            "log25_susp_ticks": l25.get("susp", 0),
            "log25_reanc": l25.get("reanc", 0),
            "log79_80_m2_ev": real_flights[m].get("log79", {}).get("m2_ev", 0)
                              + real_flights[m].get("log80", {}).get("m2_ev", 0),
            "cpu_med_us": _r(med_us, 1),
            "cpu_p95_us": _r(p95_us, 1),
            "nano_core_pct_15hz": _r(med_us * 1e-3 * NANO_FACTOR * 15.0 / 10.0, 3),
        }

    log25_deep = _replay_log25_vio_live(modes)
    return {
        "synth_summary": synth_summary,
        "synth_detail": synth_detail,
        "real_summary": real_summary,
        "real_flights": real_flights,
        "log25_deep_vio_live": log25_deep,
    }


# =============================================================================
# SUITE 2: SPECULAR-IMMUNE & GYRO-DEROTATED OPTICAL FLOW (BELLY CAMERA)
# =============================================================================


def _equidistant_project(rx, ry, f, cx, cy, max_th):
    """Project unit-height floor rays (rx, ry) back into 150-deg equidistant pixel coords."""
    r_fl = np.hypot(rx, ry)
    th = np.arctan(r_fl)
    ok = th < max_th
    r_px = f * th
    scale = np.where(r_fl > 1e-12, r_px / np.where(r_fl > 1e-12, r_fl, 1.0), 0.0)
    return np.stack([cx + rx * scale, cy + ry * scale], axis=1).astype(np.float32), ok


def _specular_mask(g, base_mask):
    """Fast specular highlight + reflection boundary mask (~0.18 ms at 640x360, Python 3.6/cv2).
    Masks BOTH saturated reflection cores (I >= 215 or top-percentile spike) AND sharp
    bright-over-local-mean ceiling glare edges so Shi-Tomasi never seeds corners on reflections."""
    # Local background via fast boxFilter on 2x downsampled image (~0.06 ms)
    small = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    bg_s = cv2.boxFilter(small, cv2.CV_16S, (19, 19), normalize=True)
    diff_s = small.astype(np.int16) - bg_s
    # Core saturated highlight OR bright local glare ridge (+28 DN above local background & > 175 DN)
    glare_s = ((small >= 218) | ((small >= 172) & (diff_s >= 26))).astype(np.uint8) * 255
    if int(glare_s.max()) > 0:
        # Dilate by 7 px at half-res (= 14 px at full-res) to kill the entire outer bloom halo where corners fire!
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        glare_s = cv2.dilate(glare_s, k_dil)
        glare = cv2.resize(glare_s, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        spec_frac = float(np.mean(glare > 0))
        out_mask = cv2.bitwise_and(base_mask, cv2.bitwise_not(glare))
        return out_mask, glare, spec_frac
    return base_mask, None, 0.0


class SotaBellyTracker(object):
    """Unified SOTA belly optical-flow tracker supporting 4 research variants on identical frames:
      - 'spec_fb_irls':     Dynamic Specular Mask + Local CLAHE + Kalal 2010 FB-KLT + MAD-IRLS
      - 'gyro_spec_klt':    Equidistant Gyro-Predicted KLT Prior + SpecMask + CLAHE + FB-KLT + RANSAC
      - 'masked_phase':     Specular-Inpainted Gyro-Derotated Subpixel Phase Correlation (Foroosh 2002)
      - 'hybrid_klt_phase': GyroDerot_SpecKLT primary with Masked_PhaseCorr fallback on low-corner frames
    """

    def __init__(self, w, h, mode="gyro_spec_klt"):
        self.w, self.h = int(w), int(h)
        self.mode = mode
        self.base_mask = bf_mod.mask_img(w, h)
        self._f = (w / 2.0) / math.radians(75.0)
        self._cx = w / 2.0 - 0.5
        self._cy = h / 2.0 - 0.5
        self._max_th = math.radians(70.0)
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self.key_img = self.key_pts = self.key_rays = self.key_ok = None
        self.key_t = 0.0
        self._prev_pose = (1.0, 0.0, 0.0, 0.0)
        self._key_drot = [0.0, 0.0, 0.0]  # accumulated gyro (dr, dp, dyaw) since keyframe
        # Phase correlation precomputed Hanning window on 160x90 central ROI
        self._pw, self._ph = 160, 90
        self._han = cv2.createHanningWindow((self._pw, self._ph), cv2.CV_32F)
        self._prev_phase_roi = None

    def _rays_f32(self, pts):
        dx = pts[:, 0] - self._cx
        dy = pts[:, 1] - self._cy
        r = np.hypot(dx, dy)
        th = r / self._f
        ok = th < self._max_th
        t = np.tan(np.minimum(th, self._max_th))
        scale = np.where(r > 1e-12, t / np.where(r > 1e-12, r, 1.0), 0.0)
        return np.stack([dx * scale, dy * scale], axis=1).astype(np.float32), ok

    def _preprocess(self, g):
        """Specular mask + adaptive diffuse-region CLAHE (only on dim/polished floors with 1.8 <= std < 14 DN,
        avoiding ~2.5 ms full-frame CLAHE overhead on normal textured concrete floors)."""
        mask, glare, spec_frac = _specular_mask(g, self.base_mask)
        if glare is not None and spec_frac > 0.002:
            diff_px = g[mask > 0]
            fill_v = int(np.median(diff_px)) if len(diff_px) > 64 else 128
            g_clean = np.where(glare > 0, np.uint8(fill_v), g)
        else:
            g_clean = g
        # Subsampled diffuse std (~0.02 ms)
        sub_m = mask[::4, ::4] > 0
        diff_std = float(np.std(g_clean[::4, ::4][sub_m])) if int(sub_m.sum()) > 32 else 0.0
        # Adaptive CLAHE: enhance dim/low-contrast diffuse floors without wasting CPU on high-contrast floors
        if 1.8 <= diff_std < 14.0:
            g_enh = self._clahe.apply(g_clean)
        else:
            g_enh = g_clean
        return g_enh, mask, spec_frac, diff_std

    def _new_key(self, g_raw, g_enh, mask, diff_std, t):
        self.key_img, self.key_t = g_enh.copy(), t
        self._prev_pose = (1.0, 0.0, 0.0, 0.0)
        self._key_drot = [0.0, 0.0, 0.0]
        if diff_std < 1.8:
            self.key_pts = self.key_rays = self.key_ok = None
            return
        pts = cv2.goodFeaturesToTrack(g_enh, 250, 0.01, 8, mask=mask, blockSize=5)
        if pts is not None and len(pts) > 0:
            eigs = cv2.cornerMinEigenVal(g_raw, 5)
            xi = np.clip(np.rint(pts[:, 0, 0]).astype(np.int32), 0, self.w - 1)
            yi = np.clip(np.rint(pts[:, 0, 1]).astype(np.int32), 0, self.h - 1)
            pts = pts[eigs[yi, xi] >= 4.0e-5]
        if pts is not None and len(pts) >= 12:
            self.key_pts = pts
            self.key_rays, self.key_ok = self._rays_f32(pts.reshape(-1, 2))
        else:
            self.key_pts = self.key_rays = self.key_ok = None

    def _predict_pts_from_gyro(self, pts_key, rays_key, d_yaw):
        """Exact equidistant-lens gyro rotational prior from keyframe -> current frame:
        b_prev = R(pose_prev)^T (a - t_prev), then b_cur = R(-d_yaw) @ b_prev."""
        c0, s0, x0, y0 = self._prev_pose
        rx = rays_key[:, 0] - x0
        ry = rays_key[:, 1] - y0
        bx_p = c0 * rx + s0 * ry
        by_p = -s0 * rx + c0 * ry
        # Rotate floor rays in camera frame by -d_yaw (world yaw +d_yaw rotates scene -d_yaw in camera)
        cd, sd = math.cos(d_yaw), math.sin(d_yaw)
        bx = cd * bx_p + sd * by_p
        by = -sd * bx_p + cd * by_p
        p_pred, okp = _equidistant_project(bx, by, self._f, self._cx, self._cy, self._max_th)
        out = pts_key.copy()
        out[okp, 0, :] = p_pred[okp]
        return out

    def _phase_step(self, g_enh, mask, d_yaw, diff_std):
        """Foroosh (2002) subpixel phase correlation on gyro-derotated central ROI."""
        y0, y1, x0, x1 = self.h // 4, 3 * self.h // 4, self.w // 4, 3 * self.w // 4
        roi = cv2.resize(g_enh[y0:y1, x0:x1], (self._pw, self._ph), interpolation=cv2.INTER_AREA).astype(np.float32)
        roi -= float(roi.mean())
        # Strict diffuse-texture gate (rejects blank shiny floors + residual outer glare bloom!)
        if diff_std < 2.2 or float(np.std(roi)) < 2.2 or self._prev_phase_roi is None:
            self._prev_phase_roi = roi
            return float("nan"), float("nan"), float("nan"), 0
        prev_r = self._prev_phase_roi
        if abs(d_yaw) > 1e-4:
            M_rot = cv2.getRotationMatrix2D((self._pw * 0.5, self._ph * 0.5), math.degrees(d_yaw), 1.0)
            prev_r = cv2.warpAffine(prev_r, M_rot, (self._pw, self._ph), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        (sx, sy), resp = cv2.phaseCorrelate(prev_r, roi, window=self._han)
        self._prev_phase_roi = roi
        if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(resp)) or resp < 0.16:
            return float("nan"), float("nan"), float("nan"), 0
        step_x = -2.0 * sx / self._f
        step_y = -2.0 * sy / self._f
        if math.hypot(step_x, step_y) > 1.5:
            return float("nan"), float("nan"), float("nan"), 0
        return float(step_x), float(step_y), float(d_yaw), int(round(resp * 100.0))

    def step(self, g, t, d_yaw=0.0):
        g_enh, mask, _spec_frac, diff_std = self._preprocess(g)
        if self.mode == "masked_phase":
            return self._phase_step(g_enh, mask, d_yaw, diff_std)

        if self.key_img is None:
            self._new_key(g, g_enh, mask, diff_std, t)
            if self.mode == "hybrid_klt_phase":
                self._phase_step(g_enh, mask, d_yaw, diff_std)
            return float("nan"), float("nan"), float("nan"), 0

        self._key_drot[2] += d_yaw
        cur_pose, nin = None, 0
        if self.key_pts is not None and len(self.key_pts) >= 12 and diff_std >= 1.8:
            if self.mode in ("gyro_spec_klt", "hybrid_klt_phase"):
                p_init = self._predict_pts_from_gyro(self.key_pts, self.key_rays, d_yaw)
                nxt, st_f, _ = cv2.calcOpticalFlowPyrLK(
                    self.key_img, g_enh, self.key_pts, p_init,
                    winSize=(21, 21), maxLevel=4, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                )
            else:
                nxt, st_f, _ = cv2.calcOpticalFlowPyrLK(self.key_img, g_enh, self.key_pts, None,
                                                        winSize=(21, 21), maxLevel=4)
            st = (st_f.ravel() == 1) if st_f is not None else np.zeros(len(self.key_pts), dtype=bool)
            if int(st.sum()) >= 12:
                # Reject points that landed inside a specular glare patch in the current frame!
                p1_all = nxt[st].reshape(-1, 2)
                x1i = np.clip(np.rint(p1_all[:, 0]).astype(np.int32), 0, self.w - 1)
                y1i = np.clip(np.rint(p1_all[:, 1]).astype(np.int32), 0, self.h - 1)
                in_diff = mask[y1i, x1i] > 0

                # Fast Kalal et al. (ICPR 2010) Forward-Backward check (initialized at key_pts -> converges in 1-2 levels)
                back, st_b, _ = cv2.calcOpticalFlowPyrLK(
                    g_enh, self.key_img, nxt[st], self.key_pts[st].copy(),
                    winSize=(11, 11), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                )
                fb_ok = (st_b.ravel() == 1) if st_b is not None else np.zeros(int(st.sum()), dtype=bool)
                fb_err = np.linalg.norm(back.reshape(-1, 2) - self.key_pts[st].reshape(-1, 2), axis=1)
                fb_ok = fb_ok & (fb_err <= 1.2)

                p0_st = self.key_pts[st].reshape(-1, 2)
                ncc_ok = bf_mod._patch_ncc(self.key_img, g_enh, p0_st, p1_all, half=3) >= 0.45
                b, okb = self._rays_f32(p1_all)
                a = self.key_rays[st]
                k = self.key_ok[st] & okb & ncc_ok & fb_ok & in_diff
                if int(k.sum()) >= 12:
                    ak, bk = a[k], b[k]
                    M, inl = cv2.estimateAffinePartial2D(
                        bk, ak, method=cv2.RANSAC, ransacReprojThreshold=0.012,
                        maxIters=500, confidence=0.99,
                    )
                    if M is not None and inl is not None:
                        inlm = inl.ravel() > 0
                        nin = int(inlm.sum())
                        # MAD-based Huber/Tukey refinement on inlier residuals (suppresses any residual glare pull)
                        if nin >= 12:
                            pred = bk @ M[:, :2].T + M[:, 2]
                            res_v = np.linalg.norm(pred - ak, axis=1)
                            med_r = float(np.median(res_v[inlm]))
                            mad_r = float(np.median(np.abs(res_v[inlm] - med_r))) * 1.4826
                            thr_mad = max(0.008, med_r + 2.5 * mad_r)
                            inlm2 = res_v <= thr_mad
                            if int(inlm2.sum()) >= 12:
                                # Closed-form 2D similarity (Kabsch/Umeyama) refit on MAD-clean inliers
                                a2, b2 = ak[inlm2], bk[inlm2]
                                ma, mb = a2.mean(0), b2.mean(0)
                                da2, db2 = a2 - ma, b2 - mb
                                c_num = float((db2[:, 0] * da2[:, 0] + db2[:, 1] * da2[:, 1]).sum())
                                s_num = float((db2[:, 0] * da2[:, 1] - db2[:, 1] * da2[:, 0]).sum())
                                den = float((db2 * db2).sum())
                                if den > 1e-9:
                                    m00 = c_num / den
                                    m10 = s_num / den
                                    s = math.hypot(m00, m10)
                                    tx = float(ma[0] - (m00 * mb[0] - m10 * mb[1]))
                                    ty = float(ma[1] - (m10 * mb[0] + m00 * mb[1]))
                                    nin = int(inlm2.sum())
                                else:
                                    m00, m10 = float(M[0, 0]), float(M[1, 0])
                                    tx, ty = float(M[0, 2]), float(M[1, 2])
                                    s = math.hypot(m00, m10)
                            else:
                                m00, m10 = float(M[0, 0]), float(M[1, 0])
                                tx, ty = float(M[0, 2]), float(M[1, 2])
                                s = math.hypot(m00, m10)
                            if (nin >= 12 and 0.9 < s < 1.1 and math.isfinite(tx) and math.isfinite(ty)
                                    and math.hypot(tx - self._prev_pose[2], ty - self._prev_pose[3]) < 2.0):
                                cur_pose = (m00 / s, m10 / s, tx, ty)

        if self.mode == "hybrid_klt_phase":
            ph_out = self._phase_step(g_enh, mask, d_yaw, diff_std)
        else:
            ph_out = None

        if cur_pose is None:
            self._new_key(g, g_enh, mask, diff_std, t)
            if self.mode == "hybrid_klt_phase" and ph_out is not None and math.isfinite(ph_out[0]):
                return ph_out
            return float("nan"), float("nan"), float("nan"), nin

        c0, s0, x0, y0 = self._prev_pose
        c1, s1, x1, y1 = cur_pose
        dx_, dy_ = x1 - x0, y1 - y0
        step_x = c0 * dx_ + s0 * dy_
        step_y = -s0 * dx_ + c0 * dy_
        step_yaw = math.atan2(c0 * s1 - s0 * c1, c0 * c1 + s0 * s1)
        self._prev_pose = cur_pose
        # With gyro-prior, keyframe can ride up to 45 deg yaw seamlessly without forced resets!
        yaw_lim = math.radians(45.0) if self.mode in ("gyro_spec_klt", "hybrid_klt_phase") else math.radians(15.0)
        if (t - self.key_t > 0.5) or (t < self.key_t) or abs(math.atan2(s1, c1)) > yaw_lim or nin < 30:
            self._new_key(g, g_enh, mask, diff_std, t)
        return float(step_x), float(step_y), float(step_yaw), nin


def _make_floor_texture(size=1024, contrast_dn=40.0, tile_px=64, seed=42):
    """Create a realistic indoor tiled concrete floor texture (unit: 100 px = 1.0 m)."""
    rng = np.random.default_rng(seed)
    base = np.full((size, size), 122.0, dtype=np.float32)
    if contrast_dn > 0.0:
        # Subtle concrete micro-grain (low-pass filtered noise)
        noise = rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (5, 5), 1.2)
        noise = cv2.resize(noise, (size, size), interpolation=cv2.INTER_LINEAR)
        noise = noise / max(float(np.std(noise)), 1e-6)
        base += noise * (0.28 * contrast_dn)
        # Tile grout lines + subtle tile-to-tile tone variation + sparse surface scuffs
        for y in range(0, size, tile_px):
            base[y:y + 2, :] -= 0.45 * contrast_dn
        for x in range(0, size, tile_px):
            base[:, x:x + 2] -= 0.45 * contrast_dn
        for _ in range(180):
            cx, cy = int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10))
            rad = int(rng.integers(2, 6))
            dv = float(rng.choice([-1.0, 1.0])) * 0.50 * contrast_dn
            cv2.circle(base, (cx, cy), rad, float(base[cy, cx] + dv), -1)
    return np.clip(base, 20.0, 200.0).astype(np.float32)


def _render_belly_frame(floor_tex, px_m, py_m, yaw, h_m, w=640, h=360,
                        glare_frac=0.0, glare_shift_px=(0.0, 0.0), read_noise=1.2, rng=None,
                        _cache={}):
    """Render an exact 150-deg equidistant downward belly frame at (px_m, py_m, yaw, h_m)
    plus optional physical specular ceiling fluorescent reflections at virtual depth ~6 m."""
    key = (w, h)
    if key not in _cache:
        f = (w / 2.0) / math.radians(75.0)
        cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        r = np.hypot(dx, dy)
        th = r / f
        t = np.tan(np.minimum(th, math.radians(72.0)))
        sc = np.where(r > 1e-9, t / np.where(r > 1e-9, r, 1.0), 0.0)
        _cache[key] = (dx * sc, dy * sc, (th < math.radians(72.0)))
    rx, ry, valid = _cache[key]
    c, s = math.cos(yaw), math.sin(yaw)
    # World floor coordinates (m) -> texture pixels (100 px/m, wrapped modulo tex size)
    wx = px_m + h_m * (c * rx - s * ry)
    wy = py_m + h_m * (s * rx + c * ry)
    sz = floor_tex.shape[0]
    map_x = np.mod(wx * 100.0 + sz * 0.5, sz).astype(np.float32)
    map_y = np.mod(wy * 100.0 + sz * 0.5, sz).astype(np.float32)
    img = cv2.remap(floor_tex, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    # Add realistic specular fluorescent ceiling strips (virtual reflection moves at ~0.18x floor speed or opposite on pitch!)
    if glare_frac > 0.0:
        gx_off, gy_off = glare_shift_px
        # Ceiling strip grid in image coords (shifted by virtual reflection parallax)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u = xx - w * 0.5 - gx_off
        v = yy - h * 0.5 - gy_off
        # Rotate reflection strips by camera yaw
        ur = c * u + s * v
        vr = -s * u + c * v
        strip_w = 55.0 if glare_frac >= 0.40 else 36.0
        glare_mask = (
            ((np.abs(vr - 55.0) < strip_w) & (np.abs(ur) < 220.0))
            | ((np.abs(vr + 75.0) < strip_w) & (np.abs(ur - 30.0) < 200.0))
        )
        if glare_frac >= 0.40:
            glare_mask = glare_mask | ((np.abs(ur + 140.0) < 42.0) & (np.abs(vr) < 150.0))
        # Crisp bright reflection core with realistic soft bloom halo + internal fixture grid edges (corner trap!)
        glare_f = cv2.GaussianBlur(glare_mask.astype(np.float32), (9, 9), 2.5)
        # Add subtle internal diffuser ribs inside the glare strip (strong fake corners!)
        ribs = 0.5 + 0.5 * np.cos(ur * 0.35) * np.cos(vr * 0.35)
        img = img + glare_f * (125.0 + 30.0 * ribs)

    if rng is not None and read_noise > 0.0:
        img = img + rng.normal(0.0, read_noise, img.shape).astype(np.float32)
    img = np.where(valid, img, 10.0)
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def run_suite2_optical_flow():
    """Suite 2: Synthetic Specular/Fast-Yaw Matrix + Real Belly Video + Real log27 Yaw-Turn Replay."""
    w, h = 640, 360
    fps = 15.0
    dt = 1.0 / fps
    h_m = 1.2
    scenarios = [
        ("S1_textured_normal",         42.0, 0.00, 0.70, 0.0,   0.0, False),
        ("S2_polished_glare25",        12.0, 0.25, 0.80, 0.0,   0.0, False),
        ("S3_polished_glare45_pitch",  12.0, 0.45, 0.75, 0.0,  22.0, False),
        ("S4_blank_shiny_white_alias",  0.0, 0.35, 0.80, 0.0,   0.0, True),
        ("S5_fast_yaw_60dps",          32.0, 0.00, 0.40, 60.0,  0.0, False),
        ("S6_fast_yaw_110dps_glare25", 20.0, 0.25, 0.45, 110.0, 0.0, False),
        ("S7_dim_low_contrast_4dn",     5.0, 0.00, 0.55, 0.0,   0.0, False),
    ]
    tracker_modes = ("prod_klt", "spec_fb_irls", "gyro_spec_klt", "masked_phase", "hybrid_klt_phase")
    synth_res = {}
    lat_ms = {m: [] for m in tracker_modes}

    for sc_name, c_dn, g_frac, vx_true, wz_dps, g_opp_px_s, must_reject in scenarios:
        tex = _make_floor_texture(contrast_dn=c_dn, seed=42)
        rng = np.random.default_rng(100 + len(sc_name))
        n_frames = 22
        frames = []
        gt_steps = []
        px = py = yaw = 0.0
        for fi in range(n_frames):
            # Virtual specular reflection parallax: moves much slower than floor (0.15x) or opposite during pitch
            g_sh = (-px * 18.0 + g_opp_px_s * fi * dt, 0.0)
            frames.append(_render_belly_frame(tex, px, py, yaw, h_m, w=w, h=h,
                                              glare_frac=g_frac, glare_shift_px=g_sh, read_noise=1.2, rng=rng))
            d_yaw = math.radians(wz_dps) * dt
            # True step in previous camera frame (unit-height floor units)
            dx_w = vx_true * dt
            dy_w = 0.0
            c, s = math.cos(yaw), math.sin(yaw)
            # In body/cam frame of frame fi: step = R(-yaw) @ [dx_w, dy_w] / h_m
            gt_steps.append(((c * dx_w + s * dy_w) / h_m, (-s * dx_w + c * dy_w) / h_m, d_yaw))
            px += dx_w
            yaw += d_yaw

        sc_out = {}
        for tm in tracker_modes:
            tr = bf_mod.Tracker(w, h) if tm == "prod_klt" else SotaBellyTracker(w, h, mode=tm)
            errs_mps = []
            valid_n = 0
            false_lock_n = 0
            nins = []
            for fi, fr in enumerate(frames):
                t_f = fi * dt
                dy_in = gt_steps[fi - 1][2] if fi > 0 else 0.0
                t0 = time.perf_counter()
                if tm == "prod_klt":
                    sx, sy, syaw, nin = tr.step(fr, t_f)
                else:
                    sx, sy, syaw, nin = tr.step(fr, t_f, d_yaw=dy_in)
                el_ms = (time.perf_counter() - t0) * 1e3
                if fi > 0:
                    lat_ms[tm].append(el_ms)
                    is_ok = math.isfinite(sx) and math.isfinite(sy)
                    if is_ok:
                        valid_n += 1
                        nins.append(nin)
                        if must_reject:
                            false_lock_n += 1
                        else:
                            gx, gy, _ = gt_steps[fi - 1]
                            # Convert floor-unit step to m/s error
                            err = math.hypot((sx - gx) * h_m / dt, (sy - gy) * h_m / dt)
                            errs_mps.append(err)
            n_eval = n_frames - 1
            sc_out[tm] = {
                "tracked_pct": _r(100.0 * valid_n / n_eval, 1),
                "rmse_mps": _r(math.sqrt(float(np.mean(np.square(errs_mps)))) if errs_mps else None, 3),
                "p95_mps": _r(float(np.percentile(errs_mps, 95)) if errs_mps else None, 3),
                "false_lock_pct": _r(100.0 * false_lock_n / n_eval, 1) if must_reject else 0.0,
                "nin_med": int(np.median(nins)) if nins else 0,
            }
        synth_res[sc_name] = sc_out

    # Real Tarot T810 belly camera video benchmark (first 240 frames of real flight clip)
    real_vid = {}
    vid_p = _p("data_bench/belly/flight_20261212/belly_20261209_173608_0001.mkv")
    if os.path.exists(vid_p):
        cap = cv2.VideoCapture(vid_p)
        vframes = []
        while len(vframes) < 180:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            g = fr if fr.ndim == 2 else cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if g.shape[1] != w or g.shape[0] != h:
                g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
            vframes.append(g)
        cap.release()
        if len(vframes) >= 30:
            for tm in ("prod_klt", "spec_fb_irls", "gyro_spec_klt", "hybrid_klt_phase"):
                tr = bf_mod.Tracker(w, h) if tm == "prod_klt" else SotaBellyTracker(w, h, mode=tm)
                ok_n = 0
                nins, ts_v = [], []
                for fi, g in enumerate(vframes):
                    t0 = time.perf_counter()
                    sx, sy, _syaw, nin = tr.step(g, fi * dt) if tm == "prod_klt" else tr.step(g, fi * dt, d_yaw=0.0)
                    el = (time.perf_counter() - t0) * 1e3
                    if fi > 0:
                        ts_v.append(el)
                        if math.isfinite(sx) and math.isfinite(sy):
                            ok_n += 1
                            nins.append(nin)
                real_vid[tm] = {
                    "frames": len(vframes) - 1,
                    "tracked_pct": _r(100.0 * ok_n / max(len(vframes) - 1, 1), 1),
                    "nin_med": int(np.median(nins)) if nins else 0,
                    "ms_med": _r(float(np.median(ts_v)), 2),
                    "ms_p95": _r(float(np.percentile(ts_v, 95)), 2),
                    "nano_core_pct_15fps": _r(float(np.median(ts_v)) * NANO_FACTOR * 15.0 / 10.0, 1),
                }

    # Real log27 yaw-turn (163.1..182.2 s) belly_vel blink audit (current prod BellyVel vs pre-fix strict nin>=25)
    log27_yaw = {}
    bcsv = _p("data_bench/fclog/fc_20261216_7/belly_vel_20261216_124456.csv")
    if os.path.exists(bcsv):
        with open(bcsv) as f:
            brows = list(csv.DictReader(f))
        csv_off = 1797425050.4779
        D27 = rdeb._load_ulog_min("data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg",
                                  ["vehicle_local_position", "vehicle_attitude", "vehicle_angular_velocity",
                                   "vehicle_land_detected"])
        lnd = D27[("vehicle_land_detected", 0)]
        air_t0 = float(lnd["timestamp"][np.nonzero(~lnd["landed"].astype(bool))[0][0]] * 1e-6)
        yaw_rows = [r for r in brows if 163.1 <= (float(r["t"]) - csv_off) <= 182.2]
        live_blinks = sum(1 for r in yaw_rows if int(r["sent"]) == 0)
        nin_18_24 = sum(1 for r in yaw_rows if int(r["sent"]) == 0 and 18 <= int(r["nin_med"]) < 25)
        log27_yaw = {
            "yaw_turn_ticks": len(yaw_rows),
            "live_csv_blinks": live_blinks,
            "live_blink_pct": _r(100.0 * live_blinks / max(len(yaw_rows), 1), 1),
            "blinks_with_nin_18_24": nin_18_24,
            "s5_60dps_prod_tracked_pct": synth_res["S5_fast_yaw_60dps"]["prod_klt"]["tracked_pct"],
            "s5_60dps_gyro_tracked_pct": synth_res["S5_fast_yaw_60dps"]["gyro_spec_klt"]["tracked_pct"],
            "s6_110dps_prod_tracked_pct": synth_res["S6_fast_yaw_110dps_glare25"]["prod_klt"]["tracked_pct"],
            "s6_110dps_gyro_tracked_pct": synth_res["S6_fast_yaw_110dps_glare25"]["gyro_spec_klt"]["tracked_pct"],
        }
        del D27

    lat_summary = {
        m: {
            "ms_med": _r(float(np.median(v)), 2),
            "ms_p95": _r(float(np.percentile(v, 95)), 2),
            "nano_core_pct_15fps": _r(float(np.median(v)) * NANO_FACTOR * 15.0 / 10.0, 1),
        }
        for m, v in lat_ms.items()
    }
    return {"synth_scenarios": synth_res, "latency_15fps": lat_summary,
            "real_belly_video": real_vid, "log27_yaw_analysis": log27_yaw}


# =============================================================================
# SUITE 3: PX4 v1.18 EKF2 ANALYTICAL EV+OF GAIN, GATE & DRAG/MULTI-IMU STUDY
# =============================================================================


def run_suite3_px4_ekf2():
    """Quantitative PX4 v1.18 EKF2 Kalman weight, chi2 gating, and drag-fusion SNR analysis."""
    h_m = 1.20
    P_vel = 0.08 ** 2  # steady-state EKF2 horizontal velocity prior variance (m/s)^2
    configs = [
        ("pre_dec16_of010_gate30",   0.10, 3.0, 0.14),
        ("cur_dec16_of030_gate15",   0.30, 1.5, 0.14),
        ("cur_with_of_guard_ev008",  0.30, 1.5, 0.08),
        ("rec_of035_gate15_ev008",   0.35, 1.5, 0.08),
    ]
    rows = []
    # MTF-01 alias innovation magnitude observed in real log25: 0.37..1.12 m/s (at h=1.2 m -> 0.31..0.93 rad/s)
    for name, of_n_min, of_gate, ev_sd in configs:
        r_of = (of_n_min * h_m) ** 2       # optical flow velocity variance at q=max (m/s)^2
        r_ev = ev_sd ** 2                  # EV_vel variance (m/s)^2
        k_of = P_vel / (P_vel + r_of)
        k_ev = P_vel / (P_vel + r_ev)
        of_share = k_of / (k_of + k_ev)
        # 1-sigma innovation std S_of = sqrt(P_vel + r_of)
        s_of = math.sqrt(P_vel + r_of)
        gate_mps = of_gate * s_of
        # Chi2 test ratio at log25 mild (+0.45 m/s) and severe (+1.00 m/s) MTF-01 alias
        tr_045 = (0.45 / gate_mps) ** 2
        tr_100 = (1.00 / gate_mps) ** 2
        rows.append({
            "config": name,
            "of_n_min_rads": of_n_min,
            "of_gate_sig": of_gate,
            "ev_vel_sd_mps": ev_sd,
            "of_vel_sd_at_1p2m": _r(of_n_min * h_m, 3),
            "of_kalman_share_pct": _r(100.0 * of_share, 1),
            "ev_kalman_share_pct": _r(100.0 * (1.0 - of_share), 1),
            "of_reject_thresh_mps": _r(gate_mps, 3),
            "test_ratio_0p45mps": _r(tr_045, 2),
            "test_ratio_1p00mps": _r(tr_100, 2),
        })

    # EKF2_DRAG_CTRL indoor observability SNR (c_d = 0.15 s^-1 from 11-flight SysID #175, EKF2_DRAG_NOISE=2.5 m/s^2)
    drag_snr = {}
    for v_mps in (0.3, 0.8, 1.5, 3.0):
        a_drag = 0.15 * v_mps
        # Typical PX4 EKF2_DRAG_NOISE = 2.5 m/s^2 (default), BMI088 accel vib ~ 0.35 m/s^2
        drag_snr["v_%.1fmps" % v_mps] = {
            "a_drag_mps2": _r(a_drag, 3),
            "snr_vs_vib_0p35": _r(a_drag / 0.35, 2),
            "snr_vs_px4_noise_2p5": _r(a_drag / 2.5, 3),
        }
    return {"ev_of_fusion_table": rows, "drag_ctrl_indoor_snr": drag_snr}


# =============================================================================
# SUITE 4: OPENVINS EMBEDDED JETSON NANO FRONT-END MICRO-BENCHMARK
# =============================================================================


def run_suite4_openvins_frontend():
    """Benchmarks OpenVINS front-end preprocessing & tracking under low-light D430 gain-248 shot noise,
    0.5x AE step, and 50 deg/s yaw blur (640x480 -> 320x240 downsample_cameras=true)."""
    rng = np.random.default_rng(404)
    w_full, h_full = 640, 480
    # Synthetic indoor wall+furniture scene at dim low-light (D430 raw linear Y8: black=17 DN, mean=38 DN)
    scene = np.full((h_full, w_full), 28.0, dtype=np.float32)
    # Realistic weak indoor wall panels, door frame, shelves (8-22 DN above black)
    for (x0, y0, x1, y1, val) in [
        (40, 40, 220, 420, 44.0), (260, 60, 460, 380, 38.0), (500, 30, 610, 440, 48.0),
        (70, 90, 180, 170, 62.0), (300, 120, 410, 230, 56.0), (520, 140, 590, 260, 72.0),
        (100, 260, 200, 360, 22.0), (310, 280, 430, 370, 20.0),
    ]:
        cv2.rectangle(scene, (x0, y0), (x1, y1), val, -1)
    # Fine wall texture
    t_n = cv2.GaussianBlur(rng.normal(0.0, 2.2, (h_full, w_full)).astype(np.float32), (5, 5), 1.0)
    scene = np.clip(scene + t_n, 17.0, 240.0)

    # Frame 0 (gain=200, exp=14 ms, shot noise sigma=2.5 DN)
    f0_raw = np.clip(scene + rng.normal(0.0, 2.5, scene.shape), 0.0, 255.0).astype(np.uint8)
    # Frame 1: 50 deg/s yaw shift (~18 px full-res = 9 px half-res) + 2.3 px motion blur + 0.5x AE drop!
    M_sh = np.array([[1.0, 0.0, 18.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    s1 = cv2.warpAffine(scene, M_sh, (w_full, h_full), borderMode=cv2.BORDER_REPLICATE)
    k_blur = np.zeros((1, 5), dtype=np.float32)
    k_blur[0, :] = 0.2
    s1 = cv2.filter2D(s1, -1, k_blur)
    # Apply 0.5x AE drop above black level 17 DN
    s1_ae = 17.0 + 0.5 * (s1 - 17.0)
    f1_raw = np.clip(s1_ae + rng.normal(0.0, 2.0, s1_ae.shape), 0.0, 255.0).astype(np.uint8)

    tm = rs_mod.ToneMapper()
    roi = rs_mod.parse_roi("0.1,0.25,0.9,0.875", w_full, h_full)
    p50_0, _, _ = rs_mod.roi_stats(f0_raw, roi)
    p50_1, _, _ = rs_mod.roi_stats(f1_raw, roi)
    clahe10 = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))
    fast = cv2.FastFeatureDetector_create(threshold=10, nonmaxSuppression=True)

    # Also test a fast-turn 120 deg/s shift (+24 px half-res = +48 px full-res) where standard KLT loses pyramid lock
    M_fast = np.array([[1.0, 0.0, 48.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    s2 = cv2.warpAffine(scene, M_fast, (w_full, h_full), borderMode=cv2.BORDER_REPLICATE)
    k_blur2 = np.zeros((1, 7), dtype=np.float32)
    k_blur2[0, :] = 1.0 / 7.0
    s2 = cv2.filter2D(s2, -1, k_blur2)
    s2_ae = 17.0 + 0.5 * (s2 - 17.0)
    f2_raw = np.clip(s2_ae + rng.normal(0.0, 2.0, s2_ae.shape), 0.0, 255.0).astype(np.uint8)
    p50_2, _, _ = rs_mod.roi_stats(f2_raw, roi)

    configs = [
        ("raw_y8_ov_clahe10_50dps",   False, True,  False, False, f1_raw, p50_1, 9.0,  0.5),
        ("tonemap_ov_none_50dps",     True,  False, False, False, f1_raw, p50_1, 9.0,  0.5),
        ("tonemap_ov_gyro_fb_50dps",  True,  False, True,  True,  f1_raw, p50_1, 9.0,  0.5),
        ("tonemap_ov_none_120dps",    True,  False, False, False, f2_raw, p50_2, 24.0, 1.0),
        ("tonemap_ov_gyro_120dps",    True,  False, True,  False, f2_raw, p50_2, 24.0, 1.0),
        ("tonemap_ov_gyro_fb_120dps", True,  False, True,  True,  f2_raw, p50_2, 24.0, 1.0),
    ]
    out = {}
    for cname, use_tm, use_ov_clahe10, use_gyro, use_fb, f_next, p50_n, dx_gt, dy_gt in configs:
        tm.reset()
        t_pre0 = time.perf_counter()
        if use_tm:
            lut0 = tm.lut(p50_0, 14000.0, 200.0)
            a0 = tm.process(f0_raw, lut0)
            lut1 = tm.lut(p50_n, 7000.0, 200.0)
            a1 = tm.process(f_next, lut1)
        else:
            a0, a1 = f0_raw, f_next
        g0 = cv2.pyrDown(a0)
        g1 = cv2.pyrDown(a1)
        if use_ov_clahe10:
            g0 = clahe10.apply(g0)
            g1 = clahe10.apply(g1)
        pre_ms = (time.perf_counter() - t_pre0) * 1e3 / 2.0

        kps = fast.detect(g0, None)
        n_fast_raw = len(kps)
        kps_sorted = sorted(kps, key=lambda kp: kp.response, reverse=True)[:200]
        p0 = np.array([[kp.pt[0], kp.pt[1]] for kp in kps_sorted], dtype=np.float32).reshape(-1, 1, 2)

        t_k0 = time.perf_counter()
        if use_gyro:
            p_init = p0.copy()
            p_init[:, 0, 0] += dx_gt
            p_init[:, 0, 1] += dy_gt
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, p_init, winSize=(15, 15), maxLevel=3,
                                                 flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            if use_fb:
                pb, stb, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, p0.copy(), winSize=(11, 11), maxLevel=1,
                                                      flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                st_ok = (st.ravel() == 1) & (stb.ravel() == 1) & (
                    np.linalg.norm(pb.reshape(-1, 2) - p0.reshape(-1, 2), axis=1) <= 1.5
                )
            else:
                st_ok = (st.ravel() == 1)
        else:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(15, 15), maxLevel=3)
            st_ok = (st.ravel() == 1)
        klt_ms = (time.perf_counter() - t_k0) * 1e3

        p0_2 = p0.reshape(-1, 2)
        p1_2 = p1.reshape(-1, 2)
        inb = (p0_2[:, 0] < (320.0 - dx_gt - 6.0))
        err = np.linalg.norm((p1_2 - p0_2) - np.array([dx_gt, dy_gt]), axis=1)
        true_ok = st_ok & inb & (err <= 1.0)
        false_ok = st_ok & inb & (err > 1.5)
        n_elig = int(inb.sum())
        out[cname] = {
            "fast_corners_raw": n_fast_raw,
            "tracked_elig": n_elig,
            "true_inliers": int(true_ok.sum()),
            "true_survival_pct": _r(100.0 * float(true_ok.sum()) / max(n_elig, 1), 1),
            "outlier_leaks": int(false_ok.sum()),
            "med_px_err": _r(float(np.median(err[st_ok & inb])) if int((st_ok & inb).sum()) else 99.0, 3),
            "pre_plus_klt_ms": _r(pre_ms + klt_ms, 2),
        }
    return out


def _print_report(res):
    print("=" * 116)
    print("WAVE-4 SOTA FUSION, FAULT DETECTION, SPECULAR FLOW & OPENVINS A/B BENCHMARK (runtime %.2f s, peak %.1f MB)"
          % (res["runtime_s"], res["peak_rss_mb"]))
    print("=" * 116)

    s1 = res["suite1_fdi"]
    print("\n[Suite 1A] 16-Case Synthetic Wind/Drag/Alias/Stealth-Pull ROC (8 Hard Negatives vs 8 Positives)")
    for m, v in s1["synth_summary"].items():
        print("  %-15s | FP=%d/%d | TP=%d/%d | Clean0Reanc=%d/8 | PosReanc=%2d | MedOnset=%5ss | Stealth=%5ss | VIO_M2=%d"
              % (m, v["fp"], v["neg"], v["tp"], v["pos"], v["clean_0reanc_tp"], v["tot_pos_reanc"],
                 str(v["med_onset_s"]), str(v["stealth_onset_s"]), v["vio_runaway_m2_ev"]))

    print("\n[Suite 1B] All 11 Real Kakute H7 Flights (10 Clean Flights FP vs Real log25 MTF-01 Aliasing)")
    for m, v in s1["real_summary"].items():
        print("  %-15s | Clean10 FP: %2d/10 flts, %2d ev, %3d susp | log25: ev=%d susp=%3d reanc=%2d | M2(79/80)=%d | CPU=%5.1fus (Nano %.3f%%)"
              % (m, v["clean10_fp_flights"], v["clean10_fp_events"], v["clean10_fp_susp_ticks"],
                 v["log25_ev"], v["log25_susp_ticks"], v["log25_reanc"], v["log79_80_m2_ev"],
                 v["cpu_med_us"], v["nano_core_pct_15hz"]))

    print("\n[Suite 1C] Real log25 Raw OpenVINS vio_live.log Replay (MTF-01 Aliasing Window t=114.5..121.5 s)")
    for m, v in s1.get("log25_deep_vio_live", {}).items():
        print("  %-15s | vio=%2d/%2d hold=%2d vel=%2d | reanc=%d pois_ev=%d pois_why=%2d drift=%d first_susp=%s"
              % (m, v["vio_ticks"], v["win_ticks"], v["holdover_ticks"], v["ev_vel_ticks"],
                 v["reanchors"], v["ekf_poison_events"], v["pois_why"], v["drift_rej"], str(v["first_susp_t"])))

    s2 = res["suite2_optical_flow"]
    print("\n[Suite 2A] Specular Polished White Floor & Fast-Yaw (60-110 deg/s) Optical-Flow Stress Matrix")
    for sc, row in s2["synth_scenarios"].items():
        parts = []
        for tm in ("prod_klt", "spec_fb_irls", "gyro_spec_klt", "masked_phase", "hybrid_klt_phase"):
            v = row[tm]
            if sc.startswith("S4_"):
                parts.append("%s:flk=%.0f%%" % (tm[:6], v["false_lock_pct"]))
            else:
                parts.append("%s:%.0f%%/%.3f" % (tm[:6], v["tracked_pct"], v["rmse_mps"] if v["rmse_mps"] is not None else 9.99))
        print("  %-26s | %s" % (sc, " | ".join(parts)))
    print("  Latency (640x360 @ 15 fps):",
          " | ".join("%s=%.2fms(N:%.1f%%)" % (k, v["ms_med"], v["nano_core_pct_15fps"])
                     for k, v in s2["latency_15fps"].items()))
    if s2["real_belly_video"]:
        print("  Real Tarot T810 Belly Video:",
              " | ".join("%s=%.1f%%(nin=%d,%.2fms)" % (k, v["tracked_pct"], v["nin_med"], v["ms_med"])
                         for k, v in s2["real_belly_video"].items()))
    if s2["log27_yaw_analysis"]:
        print("  Real log27 Yaw Turn:", s2["log27_yaw_analysis"])

    s3 = res["suite3_px4_ekf2"]
    print("\n[Suite 3] PX4 v1.18 EKF2 EV+OF Analytical Weighting & Gate Matrix (h=1.2 m)")
    for row in s3["ev_of_fusion_table"]:
        print("  %-24s | OF_sd=%.2fm/s | K_share OF/EV=%4.1f%%/%4.1f%% | gate=%.2fm/s | TR@0.45=%.2f TR@1.00=%.2f"
              % (row["config"], row["of_vel_sd_at_1p2m"], row["of_kalman_share_pct"], row["ev_kalman_share_pct"],
                 row["of_reject_thresh_mps"], row["test_ratio_0p45mps"], row["test_ratio_1p00mps"]))

    s4 = res["suite4_openvins_frontend"]
    print("\n[Suite 4] OpenVINS Front-End (Dim Gain-200 + 0.5x AE Drop + 50 deg/s Blur, 320x240)")
    for k, v in s4.items():
        print("  %-25s | FAST_raw=%4d | TrueInl=%3d/%3d (%5.1f%%) | OutLeaks=%2d | MedErr=%.3fpx | %.2fms"
              % (k, v["fast_corners_raw"], v["true_inliers"], v["tracked_elig"], v["true_survival_pct"],
                 v["outlier_leaks"], v["med_px_err"], v["pre_plus_klt_ms"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-out", default="", help="Optional path to save full JSON results")
    args = ap.parse_args()
    t0 = time.time()
    s1 = run_suite1_fdi()
    s2 = run_suite2_optical_flow()
    s3 = run_suite3_px4_ekf2()
    s4 = run_suite4_openvins_frontend()
    res = {
        "runtime_s": round(time.time() - t0, 2),
        "peak_rss_mb": round(_proc_vmhwm_mb(), 1),
        "suite1_fdi": s1,
        "suite2_optical_flow": s2,
        "suite3_px4_ekf2": s3,
        "suite4_openvins_frontend": s4,
    }
    _print_report(res)
    if args.json_out:
        d = os.path.dirname(os.path.abspath(args.json_out))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
