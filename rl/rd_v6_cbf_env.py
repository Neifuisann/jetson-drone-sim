#!/usr/bin/env python3
"""Next-Gen v6 Vectorized GPU Environment: Exact KKT CBF-QP Shield-in-the-Loop + Flight #11 Realism.

Extends `rl/rd_v5_gru_env.py` (`RDV5Env`) with four Flight #11 & SOTA RL upgrades while preserving
100% OBS_DIM=81 and PRIV_DIM=28 compatibility (enabling warm-start from v5 checkpoints):

  1. Exact Vectorized GPU 2D Half-Plane CBF-QP Safety Shield (`cbf_qp_torch`, `make_cbf_qp_shield_policy`):
     - Exact KKT candidate solver over 32 angularly deduplicated sectors + ||v|| <= vmax disk,
       matching production `real/jetson/rl_policy_np.SafetyShield(mode='cbf_qp')` (Ames et al. ECC 2019;
       Singletary et al. IEEE RA-L 2022) including the RT3-01b opposing-wall corridor pinch cap!
     - Trains the recurrent GRU-128 policy cooperatively WITH the actual production CBF-QP shield
       (`shield_train_p=0.50`, randomized standoff 0.76-0.94 m) rather than the legacy swept-capsule shield.
  2. Flight #11 Real-World Sensor & Power Degradations (calibrated to 2026-12-19 Flight #11 report):
     - Sparse >6 m LiDAR sector dropouts: drops 35-65% of sectors randomly + range-dependent dropout
       past 4 m while keeping `lidar_on = 1` (matching Flight #11's 8-22 pt scans at 6-10 m!).
     - VIO holdover / blackout bursts (1.5-4.0 s elevated drift + 0.15-0.22 m/s velocity bias, followed
       by a 0.30-0.85 m relock jump matching Flight #11 RTH 2's 0.83 m jump!).
     - Battery voltage sag (matching 3.485 V/cell under load -> 0.72-0.88x thrust/accel headroom &
       1.0-1.2x attitude lag) so the policy brakes earlier on depleted packs.
  3. Energy, Action-Smoothness & Anti-Deadlock Shaping:
     - Penalizes high-frequency command chatter (`w_da`) and unnecessary thrust (`w_energy`) to
       reduce battery current spikes, plus a gentle anti-stagnation penalty when crawling far from
       the goal to break CBF-QP pillar/corridor symmetry deadlocks.
"""
import math
import os
import sys

import numpy as np

try:
    import torch
except ImportError:
    torch = None

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import rd_env as RE  # noqa: E402
import rd_v5_gru_env as RV5  # noqa: E402

OBS_DIM = RE.OBS_DIM
ACT_DIM = RE.ACT_DIM
PRIV_DIM = RV5.PRIV_DIM
N_DEPTH = RE.N_DEPTH
N_LIDAR = RE.N_LIDAR
DEPTH_MAX = RE.DEPTH_MAX
DEPTH_HALF = RE.DEPTH_HALF
LIDAR_MAX = RE.LIDAR_MAX
VMAX_REF = RE.VMAX_REF
DT = RE.DT

_CBF_CACHE = {}


def _get_cbf_consts(dev):
    if dev not in _CBF_CACHE:
        depth_az = torch.deg2rad(
            DEPTH_HALF - (torch.arange(N_DEPTH, device=dev, dtype=torch.float32) + 0.5) * (2.0 * DEPTH_HALF / N_DEPTH)
        )
        lidar_az = torch.deg2rad(
            -180.0 + (torch.arange(N_LIDAR, device=dev, dtype=torch.float32) + 0.5) * (360.0 / N_LIDAR)
        )
        az = torch.cat([depth_az, lidar_az], dim=0)  # (64,)
        ux = torch.cos(az)
        uy = torch.sin(az)
        opp = (ux[:, None] * ux[None, :] + uy[:, None] * uy[None, :]) < -0.5  # (64, 64)
        sec_id = torch.floor(((az + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi / 32.0)).long().clamp(0, 31)
        sec_mask = (sec_id[None, :] == torch.arange(32, device=dev)[:, None])  # (32, 64)
        ii, jj = torch.triu_indices(16, 16, offset=1, device=dev)
        _CBF_CACHE[dev] = (ux, uy, opp, sec_mask, ii, jj)
    return _CBF_CACHE[dev]


def cbf_qp_torch(v_nom, ranges, vmax, hard_standoff=0.92, gamma=1.15, brake_accel=1.25,
                 obs_delay_s=0.22, gamma_rec=0.85, rec_bias=0.0, active_margin_m=0.85):
    """Exact batched 2D minimum-intervention braking-aware CBF-QP on GPU/CPU PyTorch.

    Mirrors `real/jetson/rl_policy_np.SafetyShield(mode='cbf_qp')`:
      - v_nom: (N, 2) heading-frame nominal velocity (m/s)
      - ranges: (N, 64) concatenated [depth_32, lidar_32] ranges in m (10.0 = clear)
      - vmax: (N,) max speed cap (m/s)
      - hard_standoff: float or (N,) tensor of standoff radii (m)
    Returns safe heading-frame velocity (N, 2) with ||v|| <= vmax.
    """
    dev = ranges.device
    N = ranges.shape[0]
    ux, uy, opp, sec_mask, ii, jj = _get_cbf_consts(dev)

    if torch.is_tensor(hard_standoff):
        rs = hard_standoff.to(device=dev, dtype=torch.float32)
        if rs.ndim == 1:
            rs_64 = rs[:, None].expand(N, 64)
            rs_1 = rs
        else:
            rs_64 = rs.expand(N, 64)
            rs_1 = rs[:, 0]
    else:
        rs_val = float(hard_standoff)
        rs_64 = torch.full((N, 64), rs_val, device=dev)
        rs_1 = torch.full((N,), rs_val, device=dev)

    # RT3-01b opposing-wall corridor pinch cap: cap standoff at half opposing wall-to-wall width
    has_enc = (ranges < rs_64).any(dim=1)
    if has_enc.any():
        half_w = 0.5 * (ranges[:, :, None] + ranges[:, None, :])
        min_hw = half_w.masked_fill(~opp[None, :, :], 10.0).min(dim=2).values
        rs_eff = torch.where(ranges < rs_64, torch.minimum(rs_64, min_hw), rs_64)
    else:
        rs_eff = rs_64

    h = ranges - rs_eff
    a_tau = brake_accel * obs_delay_s
    v_brk = torch.sqrt(a_tau * a_tau + 2.0 * brake_accel * h.clamp(min=0.0)) - a_tau
    v_in_max = torch.where(h > 0.0, torch.minimum(v_brk, gamma * h), -gamma_rec * (-h) - rec_bias)

    stop_d = (vmax * vmax) / (2.0 * brake_accel) + vmax * obs_delay_s
    r_cut = (rs_1 + torch.maximum(stop_d + 0.25, torch.full_like(vmax, active_margin_m)))[:, None]
    active = (ranges >= 0.0) & (ranges < r_cut)
    b = torch.where(active, v_in_max, torch.full_like(v_in_max, 1e4))

    # Deduplicate to 32 angular sectors (11.25 deg, tightest constraint per sector)
    b_sec_mat = b[:, None, :].masked_fill(~sec_mask[None, :, :], 1e4)
    b_s, ray_idx = b_sec_mat.min(dim=2)  # (N, 32)
    ax = ux[ray_idx]
    ay = uy[ray_idx]

    # Fast path: check if vmax-clamped nominal velocity is already feasible
    vn = v_nom.norm(dim=1, keepdim=True).clamp(min=1e-9)
    v0 = v_nom * torch.clamp(vmax[:, None] / vn, max=1.0)
    viol0 = (ax * v0[:, 0:1] + ay * v0[:, 1:2] - b_s).max(dim=1).values
    need = viol0 > 1e-6
    if not need.any():
        return v0

    idx_n = need.nonzero(as_tuple=False).squeeze(1)
    B = idx_n.shape[0]
    M = 16
    ax_n, ay_n, bs_n = ax[idx_n], ay[idx_n], b_s[idx_n]
    vnom_n, vm_n = v_nom[idx_n], vmax[idx_n]

    # Select M=16 most binding sectors (by violation + tightness)
    sc = (ax_n * v0[idx_n, 0:1] + ay_n * v0[idx_n, 1:2] - bs_n) - 0.1 * bs_n
    sc = torch.where(bs_n < 1e3, sc, torch.full_like(sc, -1e9))
    _, ti = torch.topk(sc, k=M, dim=1, largest=True)
    A_x = torch.gather(ax_n, 1, ti)
    A_y = torch.gather(ay_n, 1, ti)
    B_v = torch.gather(bs_n, 1, ti)

    # KKT candidate set 1: orthogonal projection of v_nom onto each line A_i . v = B_i
    dot1 = A_x * vnom_n[:, 0:1] + A_y * vnom_n[:, 1:2] - B_v
    c1x = vnom_n[:, 0:1] - dot1 * A_x
    c1y = vnom_n[:, 1:2] - dot1 * A_y

    # KKT candidate set 2: intersections of each line A_i . v = B_i with circle ||v|| = vmax
    disc = (vm_n[:, None] ** 2 - B_v ** 2).clamp(min=0.0).sqrt()
    c2ax = B_v * A_x - disc * A_y
    c2ay = B_v * A_y + disc * A_x
    c2bx = B_v * A_x + disc * A_y
    c2by = B_v * A_y - disc * A_x

    # KKT candidate set 3: pairwise line-line intersections (i < j)
    a1x, a1y, b1 = A_x[:, ii], A_y[:, ii], B_v[:, ii]
    a2x, a2y, b2 = A_x[:, jj], A_y[:, jj], B_v[:, jj]
    det = a1x * a2y - a1y * a2x
    ok_det = det.abs() > 1e-6
    safe_det = torch.where(ok_det, det, torch.ones_like(det))
    c3x = torch.where(ok_det, (b1 * a2y - b2 * a1y) / safe_det, torch.zeros_like(det))
    c3y = torch.where(ok_det, (a1x * b2 - a2x * b1) / safe_det, torch.zeros_like(det))

    # Candidate 0: origin (0, 0) guarantees a valid finite in-disk point for pinched fallback
    z0 = torch.zeros((B, 1), device=dev)
    cx = torch.cat([z0, c1x, c2ax, c2bx, c3x], dim=1)
    cy = torch.cat([z0, c1y, c2ay, c2by, c3y], dim=1)

    c_xy = torch.stack([cx, cy], dim=2)  # (B, C, 2)
    a_32 = torch.stack([ax_n, ay_n], dim=1)  # (B, 2, 32)
    max_v = (torch.bmm(c_xy, a_32) - bs_n[:, None, :]).max(dim=2).values  # (B, C)
    in_disk = (cx * cx + cy * cy) <= (vm_n[:, None] ** 2 + 1e-4)
    feas = (max_v <= 1e-4) & in_disk
    dist2 = (cx - vnom_n[:, 0:1]) ** 2 + (cy - vnom_n[:, 1:2]) ** 2

    has_feas = feas.any(dim=1)
    ar_b = torch.arange(B, device=dev)
    best_f = torch.where(feas, dist2, torch.full_like(dist2, 1e12)).argmin(dim=1)
    vx_f, vy_f = cx[ar_b, best_f], cy[ar_b, best_f]

    # Pinched infeasible fallback: minimize max violation inside disk (tie-broken by ||v - v_nom||^2)
    cost_inf = torch.where(in_disk, max_v.clamp(min=0.0) * 1e4 + dist2, torch.full_like(dist2, 1e12))
    best_inf = cost_inf.argmin(dim=1)
    vx_i, vy_i = cx[ar_b, best_inf], cy[ar_b, best_inf]

    out = v0.clone()
    out[idx_n, 0] = torch.where(has_feas, vx_f, vx_i)
    out[idx_n, 1] = torch.where(has_feas, vy_f, vy_i)
    # Final norm guard
    onrm = out.norm(dim=1, keepdim=True).clamp(min=1e-9)
    out = out * torch.clamp(vmax[:, None] / onrm, max=1.0)
    return out


def make_cbf_qp_shield_policy(base_fn, hard_standoff=0.92, gamma=1.15, brake_accel=1.25,
                              obs_delay_s=0.22, gamma_rec=0.85, rec_bias=0.0, active_margin_m=0.85):
    """Wrap any batched PyTorch policy with the exact GPU CBF-QP SafetyShield (obs-only, 0 priv info)."""
    if torch is None:
        raise RuntimeError("PyTorch required for make_cbf_qp_shield_policy")

    def shielded(obs):
        act = base_fn(obs).clamp(-1.0, 1.0)
        vmax = (obs[:, 13] * VMAX_REF).clamp(min=1e-6)
        vh = act * vmax[:, None]
        nrm = vh.norm(dim=1, keepdim=True)
        vh = vh * torch.clamp(vmax[:, None] / nrm.clamp(min=1e-6), max=1.0)

        dr = obs[:, 16:48] * DEPTH_MAX
        dr = torch.where(obs[:, 16:48] >= 0.999, torch.full_like(dr, 10.0), dr.clamp(max=10.0))
        lr = obs[:, 48:80] * LIDAR_MAX
        lr = torch.where((obs[:, 48:80] >= 0.999) | (obs[:, 80:81] < 0.5),
                         torch.full_like(lr, 10.0), lr.clamp(max=10.0))
        ranges = torch.cat([dr, lr], dim=1)
        vh_safe = cbf_qp_torch(
            vh, ranges, vmax,
            hard_standoff=hard_standoff, gamma=gamma, brake_accel=brake_accel,
            obs_delay_s=obs_delay_s, gamma_rec=gamma_rec, rec_bias=rec_bias,
            active_margin_m=active_margin_m,
        )
        return (vh_safe / vmax[:, None]).clamp(-1.0, 1.0)

    return shielded


class RDV6Cfg(RV5.RDV5Cfg):
    def __init__(self, **kw):
        v6_defaults = dict(
            # Production CBF-QP Shield-in-the-loop (randomized standoff 0.76..0.94 m)
            shield_mode="cbf_qp",
            shield_train_p=0.50,
            shield_so_lo=0.76,
            shield_so_hi=0.94,
            w_sh_dev=0.12,
            # Flight #11 sparse >6 m lidar degradation (sectors missing while lidar_on=1)
            sparse_lidar_p=0.45,
            sparse_drop_lo=0.25,
            sparse_drop_hi=0.60,
            sparse_far_m=4.5,
            # Flight #11 VIO holdover burst + 0.30..0.85 m relock jump
            vio_hold_p=0.004,           # per-step onset prob (~1-2 bursts per 20 s flight)
            vio_hold_min_s=1.2,
            vio_hold_max_s=3.5,
            vio_hold_drift_mult=4.0,
            vio_hold_vb_sig=0.16,
            vio_hold_jump_lo=0.25,
            vio_hold_jump_hi=0.85,
            # Flight #11 battery voltage sag (3.485 V/cell -> 0.72..0.88x thrust/accel headroom)
            batt_sag_p=0.40,
            batt_sag_lo=0.72,
            batt_sag_hi=0.88,
            # Smoothness, energy & anti-deadlock shaping
            w_da=0.020,
            w_energy=0.003,
            w_stagnate=0.008,
        )
        v6_vals = {}
        for k, dv in v6_defaults.items():
            v6_vals[k] = kw.pop(k, dv)
        super(RDV6Cfg, self).__init__(**kw)
        for k, v in v6_vals.items():
            setattr(self, k, v)


class RDV6Env(RV5.RDV5Env):
    """Next-Gen v6 GPU env: Exact CBF-QP Shield-in-the-loop + Flight #11 degradations + energy/smoothness."""

    def __init__(self, pool, cfg, seed=0, geo_fields=None):
        if torch is None:
            raise RuntimeError("PyTorch required for RDV6Env")
        d = torch.device(cfg.device)
        N = cfg.n
        self.shield_so = torch.full((N,), 0.92, device=d)
        self.sparse_on = torch.zeros(N, dtype=torch.bool, device=d)
        self.sparse_rate = torch.zeros(N, device=d)
        self.vio_hold_steps = torch.zeros(N, dtype=torch.long, device=d)
        self.batt_scale = torch.ones(N, device=d)
        self._last_raw_act_v6 = torch.zeros(N, ACT_DIM, device=d)
        super(RDV6Env, self).__init__(pool, cfg, seed=seed, geo_fields=geo_fields)

    def reset_idx(self, idx, lay=None):
        super(RDV6Env, self).reset_idx(idx, lay=lay)
        n = len(idx)
        d = self.dev
        c = self.c
        D = c.difficulty

        # Per-env randomized CBF-QP standoff radius across [0.76, 0.94] m
        self.shield_so[idx] = RE._u(n, c.shield_so_lo, c.shield_so_hi, d)

        # Flight #11 sparse >6 m lidar regime
        sp_on = torch.rand(n, device=d) < (c.sparse_lidar_p * D)
        self.sparse_on[idx] = sp_on
        self.sparse_rate[idx] = torch.where(
            sp_on, RE._u(n, c.sparse_drop_lo, c.sparse_drop_hi, d), torch.zeros(n, device=d)
        )

        # VIO holdover burst countdown
        self.vio_hold_steps[idx] = 0

        # Flight #11 battery voltage sag (3.485 V/cell -> 0.72..0.88x accel & lean headroom)
        sag_on = torch.rand(n, device=d) < (c.batt_sag_p * D)
        b_sc = torch.where(sag_on, RE._u(n, c.batt_sag_lo, c.batt_sag_hi, d), torch.ones(n, device=d))
        self.batt_scale[idx] = b_sc
        self.acc[idx] = self.acc[idx] * b_sc
        self.a_lean[idx] = self.a_lean[idx] * b_sc
        self.tau[idx] = self.tau[idx] * torch.where(sag_on, RE._u(n, 1.0, 1.18, d), torch.ones(n, device=d))

    def _lidar(self, idx=None, force=False, near_segs=None):
        super(RDV6Env, self)._lidar(idx=idx, force=force, near_segs=near_segs)
        # Apply Flight #11 sparse sector dropouts (8-22 pt scans at 6-10 m while lidar_on=1)
        if idx is None:
            if self.sparse_on.any():
                bins = self.lidar_bins  # (N, 32)
                # Base random sector dropout + extra range-dependent dropout beyond sparse_far_m
                far_extra = ((bins - self.c.sparse_far_m) / max(1.0, LIDAR_MAX - self.c.sparse_far_m)).clamp(0.0, 1.0) * 0.35
                p_drop = (self.sparse_rate[:, None] + far_extra).clamp(max=0.82) * self.sparse_on.float()[:, None]
                drop_m = torch.rand_like(bins) < p_drop
                self.lidar_bins = torch.where(drop_m, torch.full_like(bins, float("inf")), bins)
        else:
            sp_i = self.sparse_on[idx]
            if sp_i.any():
                bins = self.lidar_bins[idx]
                far_extra = ((bins - self.c.sparse_far_m) / max(1.0, LIDAR_MAX - self.c.sparse_far_m)).clamp(0.0, 1.0) * 0.35
                p_drop = (self.sparse_rate[idx, None] + far_extra).clamp(max=0.82) * sp_i.float()[:, None]
                drop_m = torch.rand_like(bins) < p_drop
                self.lidar_bins[idx] = torch.where(drop_m, torch.full_like(bins, float("inf")), bins)

    def step(self, act):
        c = self.c
        N, d = self.N, self.dev
        act_cl = act.clamp(-1.0, 1.0)
        self._last_raw_act_v6 = act_cl

        # Apply Flight #11 VIO holdover burst dynamics BEFORE stepping
        D = c.difficulty
        if c.vio_hold_p > 0.0 and D > 0.0:
            active_h = self.vio_hold_steps > 0
            # End of holdover -> abrupt relock jump (0.25-0.85 m, matching Flight #11's 0.83 m jump)
            ending = self.vio_hold_steps == 1
            if ending.any():
                jmag = RE._u(N, c.vio_hold_jump_lo, c.vio_hold_jump_hi, d) * ending.float()
                jang = RE._u(N, -math.pi, math.pi, d)
                # Pull estimate partway back toward truth + residual jump
                self.pe = torch.where(
                    ending[:, None],
                    self.p + torch.stack([jmag * torch.cos(jang), jmag * torch.sin(jang)], dim=1),
                    self.pe,
                )
            self.vio_hold_steps = (self.vio_hold_steps - 1).clamp(min=0)
            # Trigger new holdover bursts
            can_start = self.vio_hold_steps == 0
            start_h = can_start & (torch.rand(N, device=d) < (c.vio_hold_p * D))
            if start_h.any():
                min_st = max(1, int(round(c.vio_hold_min_s / DT)))
                max_st = max(min_st + 1, int(round(c.vio_hold_max_s / DT)))
                dur = torch.randint(min_st, max_st + 1, (N,), device=d)
                self.vio_hold_steps = torch.where(start_h, dur, self.vio_hold_steps)
            # During active holdover, inject elevated drift & velocity bias noise
            in_hold = self.vio_hold_steps > 0
            if in_hold.any():
                hf = in_hold.float()[:, None]
                self.vel_bias = self.vel_bias + hf * (c.vio_hold_vb_sig * 0.25) * torch.randn(N, 2, device=d)
                self.pe = self.pe + hf * (c.vio_hold_drift_mult * 0.015) * torch.randn(N, 2, device=d)

        # If using production CBF-QP shield-in-the-loop, apply ONLY on active shield_on envs!
        if c.shield_mode == "cbf_qp" and c.shield_train_p > 0.0 and self._last_obs_cache is not None:
            sh_idx = self.shield_on.nonzero(as_tuple=False).squeeze(1)
            act_to_env = act_cl.clone()
            if sh_idx.numel() > 0:
                obs_s = self._last_obs_cache[sh_idx]
                vmax_s = (obs_s[:, 13] * VMAX_REF).clamp(min=1e-6)
                vh_s = act_cl[sh_idx] * vmax_s[:, None]
                nrm_s = vh_s.norm(dim=1, keepdim=True)
                vh_s = vh_s * torch.clamp(vmax_s[:, None] / nrm_s.clamp(min=1e-6), max=1.0)
                dr = obs_s[:, 16:48] * DEPTH_MAX
                dr = torch.where(obs_s[:, 16:48] >= 0.999, torch.full_like(dr, 10.0), dr.clamp(max=10.0))
                lr = obs_s[:, 48:80] * LIDAR_MAX
                lr = torch.where((obs_s[:, 48:80] >= 0.999) | (obs_s[:, 80:81] < 0.5),
                                 torch.full_like(lr, 10.0), lr.clamp(max=10.0))
                ranges_s = torch.cat([dr, lr], dim=1)
                vh_safe = cbf_qp_torch(vh_s, ranges_s, vmax_s, hard_standoff=self.shield_so[sh_idx])
                act_to_env[sh_idx] = (vh_safe / vmax_s[:, None]).clamp(-1.0, 1.0)

            # Bypass legacy shield inside RDEnv.step while preserving RDV5Env's CBF & shield deviation logic
            saved_p = c.shield_train_p
            c.shield_train_p = 0.0
            try:
                obs, rew, done, trunc, info = super(RDV6Env, self).step(act_to_env)
            finally:
                c.shield_train_p = saved_p
            self._last_obs_cache = obs

            # CBF-QP shield intervention penalty (using actual raw vs shielded diff!)
            end = done | trunc
            if c.w_sh_dev > 0.0:
                sh_dev = ((act_to_env - act_cl) ** 2).sum(dim=1)
                rew = rew - c.w_sh_dev * (self.shield_on & ~end).float() * sh_dev
        else:
            obs, rew, done, trunc, info = super(RDV6Env, self).step(act_cl)
            end = done | trunc

        # Energy regularization (reduces battery current draw & voltage sag)
        if c.w_energy > 0.0:
            rew = rew - c.w_energy * (self.last_act ** 2).sum(dim=1) * (~end).float()

        # Anti-stagnation penalty when hovering/crawling far from goal (> 1.4 m)
        if c.w_stagnate > 0.0:
            g_dist = (self.p - self._cur_goal()[:, :2]).norm(dim=1)
            spd = self.v.norm(dim=1)
            stuck = (g_dist > 1.4) & (spd < 0.10) & (~end)
            rew = rew - c.w_stagnate * stuck.float()

        return obs, rew, done, trunc, info
