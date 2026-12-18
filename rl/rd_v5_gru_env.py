#!/usr/bin/env python3
"""Wave-4 v5 Environment: 3D-vFOV Sub-Lidar Low Tables + 28-Dim Privileged Critic State + CBF-RL.

Extends `rl/rd_env.py` (`RDEnv`) cleanly without modifying existing Wave-3 files:
  1. Sub-lidar low-table obstacles (`h = 0.65 m`, up to `K_LOW_MAX = 2` boxes = 8 segments):
     - Invisible to overhead 2D lidar (flies above `0.65 m` at `hagl ~ 1.05..1.35 m`).
     - Visible to forward D430 `+-34.5 deg` depth ONLY beyond the 3D vertical-FOV close blind
       zone `r_blind = (hagl - h_table) / tan(v_fov_half - cam_pitch_eff) + 0.14` (~1.15-1.45 m).
     - Colliding with a low table is a real crash (`_clearance_and_closing` includes `low_segs`).
     Forces the v5 GRU-128 hidden state to retain short-term obstacle memory across both
     horizontal FOV exits and close vertical-FOV blind zones (the exact Gazebo `RL-MEM-01` mode).
  2. Unbiased Privileged Critic State `priv_obs()` (`PRIV_DIM = 28`, Baisero & Amato AAMAS 2022,
     arXiv:2105.11674; Pinto et al. RSS 2018, arXiv:1710.06542):
     Exact VIO pos/yaw/vel errors, wind+gust, nearest-obstacle clearance/closing/unit-normal,
     geodesic distance + 4-point descent gradient, dynamic bystander positions & velocities,
     and active sensor/shield/low-table flags — computed at ~0 extra GPU cost.
  3. Discrete-Time CBF-RL Safety Shaping (`CBF-RL`, ICRA 2025):
     Barrier `h(x) = clr - d_safe`, penalizes `max(0, (1 - alpha) * h_prev - h_now)^2` so
     tangential sliding through narrow doorways incurs ZERO penalty while aggressive radial
     erosion of safety margin is strictly penalized.
"""
import math

import numpy as np

try:
    import torch
except ImportError:
    torch = None

import rd_env as RE  # noqa: E402

K_LOW_MAX = 2
PRIV_DIM = 28
FAR = RE.FAR


class RDV5Cfg(RE.RDCfg):
    def __init__(self, **kw):
        # Extract v5-specific keys before calling RDCfg.__init__
        v5_defaults = dict(
            low_table_p=0.45,           # fraction of episodes with 1-2 sub-lidar 0.65 m tables
            hagl_lo=1.05,               # flight altitude band matching T810 indoor / Gazebo x500
            hagl_hi=1.35,
            low_table_h=0.65,
            cam_dz=0.22,                # D430 mount height offset matching Gazebo x500_full
            cbf_d_safe=0.45,            # physical clearance safety barrier (0.85 m center-to-wall)
            cbf_alpha=0.25,             # discrete-time CBF decay rate per 50 ms step
            w_cbf=2.0,                  # quadratic CBF violation weight
            w_sh_dev=0.15,              # CBF-RL shield intervention penalty ||u_safe - u_nom||^2
        )
        v5_vals = {}
        for k, dv in v5_defaults.items():
            v5_vals[k] = kw.pop(k, dv)
        super(RDV5Cfg, self).__init__(**kw)
        for k, v in v5_vals.items():
            setattr(self, k, v)


class RDV5Env(RE.RDEnv):
    """Wave-4 v5 GPU environment with 3D-vFOV low tables, privileged critic obs, and CBF-RL."""

    def __init__(self, pool, cfg, seed=0, geo_fields=None):
        if torch is None:
            raise RuntimeError("PyTorch required for RDV5Env")
        d = torch.device(cfg.device)
        N = cfg.n
        self.low_segs = torch.full((N, 4 * K_LOW_MAX, 4), FAR, device=d)
        self.low_segs[:, :, 2] = FAR + 0.01
        self.low_on = torch.zeros(N, dtype=torch.bool, device=d)
        self.hagl = torch.full((N,), 1.15, device=d)
        self.prev_clr = torch.full((N,), 2.0, device=d)
        self.last_clr = torch.full((N,), 2.0, device=d)
        self._step_clr = torch.full((N,), 2.0, device=d)
        self.last_v_close = torch.zeros(N, device=d)
        self.last_n_obs = torch.zeros(N, 2, device=d)
        self._in_step = False
        self._pre_reset_priv = None
        super(RDV5Env, self).__init__(pool, cfg, seed=seed, geo_fields=geo_fields)

    def _init_low_tables(self, idx):
        n = len(idx)
        d = self.dev
        D = self.c.difficulty
        p_on = self.c.low_table_p * D
        has_low = torch.rand(n, device=d) < p_on
        self.low_on[idx] = has_low
        self.hagl[idx] = RE._u(n, self.c.hagl_lo, self.c.hagl_hi, d)

        st = self.p[idx]  # (n, 2)
        g0 = self.goals[idx, 0, :2]  # (n, 2)
        g_last = self.goals[idx, (self.ngoal[idx] - 1).clamp(min=0), :2]
        # Sample up to K_LOW_MAX=2 low tables near the midpoint of start -> goal_0 / goal_last
        # with lateral offset so at least one clear passable side exists
        boxes = torch.full((n, 4 * K_LOW_MAX, 4), FAR, device=d)
        boxes[:, :, 2] = FAR + 0.01
        if p_on > 0.0:
            vec = g0 - st
            vlen = vec.norm(dim=1, keepdim=True).clamp(min=1.0)
            u_fwd = vec / vlen
            u_lat = torch.stack([-u_fwd[:, 1], u_fwd[:, 0]], dim=1)
            for k in range(K_LOW_MAX):
                active_k = has_low & (torch.ones(n, dtype=torch.bool, device=d) if k == 0
                                      else (torch.rand(n, device=d) < 0.55))
                frac = RE._u(n, 0.30, 0.72, d) if k == 0 else RE._u(n, 0.35, 0.78, d)
                lat_sign = torch.where(torch.rand(n, device=d) < 0.5, -1.0, 1.0)
                if k == 1:
                    lat_sign = -lat_sign
                lat_off = lat_sign * RE._u(n, 0.35, 1.35, d)
                cx_cy = st + vec * frac[:, None] + u_lat * lat_off[:, None]
                hx = RE._u(n, 0.24, 0.42, d)
                hy = RE._u(n, 0.24, 0.42, d)
                rad = torch.sqrt(hx * hx + hy * hy)
                # Ensure clear of start, g0, and g_last by >= rad + 1.35 m
                d_st = (cx_cy - st).norm(dim=1)
                d_g0 = (cx_cy - g0).norm(dim=1)
                d_gl = (cx_cy - g_last).norm(dim=1)
                # Ensure clear of static walls so table doesn't seal narrow doorways (< 1.25 m from wall)
                d_wall = self._seg_dist(cx_cy, self.segs[idx, :self.K_static]).min(dim=1).values
                ok = active_k & (d_st > rad + 1.35) & (d_g0 > rad + 1.35) & (d_gl > rad + 1.35) & (d_wall > rad + 1.25)

                cx = torch.where(ok, cx_cy[:, 0], torch.full_like(cx_cy[:, 0], FAR))
                cy = torch.where(ok, cx_cy[:, 1], torch.full_like(cx_cy[:, 1], FAR))
                x0, x1 = cx - hx, cx + hx
                y0, y1 = cy - hy, cy + hy
                e0 = torch.stack([x0, y0, x1, y0], dim=-1)
                e1 = torch.stack([x1, y0, x1, y1], dim=-1)
                e2 = torch.stack([x1, y1, x0, y1], dim=-1)
                e3 = torch.stack([x0, y1, x0, y0], dim=-1)
                boxes[:, 4 * k:4 * (k + 1)] = torch.stack([e0, e1, e2, e3], dim=1)
            self.low_on[idx] = (boxes[:, 0, 0] < FAR * 0.5) | (boxes[:, 4, 0] < FAR * 0.5)
        self.low_segs[idx] = boxes

    def reset_idx(self, idx, lay=None):
        if self._in_step:
            self._pre_reset_priv = self.priv_obs()
        super(RDV5Env, self).reset_idx(idx, lay=lay)
        self._init_low_tables(idx)
        # Initialize clearance cache for reset envs
        all_s = torch.cat([self.segs[idx], self.low_segs[idx]], dim=1)
        dmin = self._seg_dist(self.p[idx], all_s).min(dim=1).values - RE.DRONE_R
        self.prev_clr[idx] = dmin
        self.last_clr[idx] = dmin
        self.last_v_close[idx] = 0.0
        self.last_n_obs[idx] = 0.0

    def _clearance_and_closing(self):
        """Physical clearance & closing velocity against full-height walls, bystanders, AND low tables.
        Also returns full-height near_segs (for overhead 2D lidar) and caches nearest-obstacle unit vector."""
        # Full-height segments (walls + bystanders)
        a_f, b_f = self.segs[:, :, :2], self.segs[:, :, 2:]
        ab_f = b_f - a_f
        ap_f = self.p[:, None, :] - a_f
        t_f = ((ap_f * ab_f).sum(2) / (ab_f * ab_f).sum(2).clamp(min=1e-12)).clamp(0.0, 1.0)
        q_f = a_f + t_f[:, :, None] * ab_f
        diff_f = q_f - self.p[:, None, :]
        dist_f = diff_f.norm(dim=2)
        k = min(RE.K_NEAR, self.segs.shape[1])
        top_i = dist_f.topk(k, dim=1, largest=False).indices
        near_full = torch.gather(self.segs, 1, top_i[:, :, None].expand(-1, -1, 4))

        # Low-table segments (8 segments)
        a_l, b_l = self.low_segs[:, :, :2], self.low_segs[:, :, 2:]
        ab_l = b_l - a_l
        ap_l = self.p[:, None, :] - a_l
        t_l = ((ap_l * ab_l).sum(2) / (ab_l * ab_l).sum(2).clamp(min=1e-12)).clamp(0.0, 1.0)
        q_l = a_l + t_l[:, :, None] * ab_l
        diff_l = q_l - self.p[:, None, :]
        dist_l = diff_l.norm(dim=2)

        dist_all = torch.cat([dist_f, dist_l], dim=1)
        diff_all = torch.cat([diff_f, diff_l], dim=1)
        dmin, imin = dist_all.min(1)
        ar = torch.arange(self.N, device=self.dev)
        n_obs = diff_all[ar, imin] / dmin.clamp(min=1e-6)[:, None]
        v_close = (self.v * n_obs).sum(1)
        clr = dmin - RE.DRONE_R

        self.last_clr = clr
        self._step_clr = clr
        self.last_v_close = v_close
        self.last_n_obs = n_obs
        return clr, v_close, near_full

    def _depth(self, idx=None, near_segs=None):
        """D430 forward depth with 11-deg pitch-down vertical FOV, glare patches, AND
        3D vertical-FOV close blind zone for sub-lidar 0.65 m low tables!"""
        c = self.c
        if idx is None:
            p, yaw, aa, cam_pitch = self.p, self.yaw, self.aa, self.cam_pitch
            hole_p, speck_p = self.hole_p, self.speck_p
            segs_f = near_segs if near_segs is not None else self._near(p, self.segs)
            segs_l = self.low_segs
            hagl = self.hagl
            n = self.N
        else:
            p, yaw, aa, cam_pitch = self.p[idx], self.yaw[idx], self.aa[idx], self.cam_pitch[idx]
            hole_p, speck_p = self.hole_p[idx], self.speck_p[idx]
            segs_f = self._near(p, self.segs[idx])
            segs_l = self.low_segs[idx]
            hagl = self.hagl[idx]
            n = len(idx)

        ang = yaw[:, None] + self.depth_off[None, :]
        r_full = self._raycast(p, ang, segs_f)
        r_low = self._raycast(p, ang, segs_l)

        # Effective pitch of D430 optical axis (body pitch + nose-down mount)
        cv, sv = torch.cos(yaw), torch.sin(yaw)
        ab_x = cv * aa[:, 0] + sv * aa[:, 1]
        pitch = -torch.atan(ab_x / RE.G)
        eff_pitch = pitch + cam_pitch  # negative = looking further down

        # 3D vertical-FOV close blind zone for low tables (h=0.65 m):
        # Lower edge of vertical FOV points downward at angle = v_fov_half - eff_pitch (in rad).
        # Wait: eff_pitch is negative when nose-down, so downward reach angle is v_fov_half + (-eff_pitch).
        # For Gazebo x500_full (cam_pitch=0, v_fov_half=28.2 deg, hagl=1.05, cam_dz=0.22 -> cam_z=1.27):
        #   r_blind = (cam_z - 0.65) / tan(28.2 deg) + 0.14 = 1.29 m!
        # With nose-down cam_pitch (~ -10 deg), randomize mount offset so blind zone spans 0.85..1.45 m.
        down_ang = (math.radians(c.v_fov_half_deg) - 0.5 * eff_pitch).clamp(min=math.radians(18.0), max=math.radians(48.0))
        r_blind = ((hagl + c.cam_dz - c.low_table_h) / torch.tan(down_ang) + 0.14).clamp(min=0.85, max=1.55)
        r_low = torch.where(r_low >= r_blind[:, None], r_low, torch.full_like(r_low, float("inf")))

        # Merge full-height and visible low-table rays
        r = torch.minimum(r_full, r_low)

        r = r + (0.015 + 0.004 * r.clamp(max=RE.DEPTH_MAX) ** 2) * torch.randn_like(r)
        # Pitch-down vertical FOV upper-range truncation on walls/obstacles
        r_max_eff = torch.where(
            eff_pitch < -math.radians(15.0),
            (1.15 / torch.tan((-eff_pitch - math.radians(15.0)).clamp(min=0.05))).clamp(min=2.4, max=RE.DEPTH_MAX),
            torch.full_like(eff_pitch, RE.DEPTH_MAX),
        )[:, None]
        miss = (r < c.depth_rmin) | (r > r_max_eff) | (torch.rand_like(r) < hole_p[:, None])
        r = torch.where(miss, torch.full_like(r, float("inf")), r)
        r = r.view(n, RE.N_DEPTH, RE.DEPTH_RAYS).min(2).values

        # Contiguous glare / shiny-floor blind patches (4-12 adjacent depth bins -> inf)
        if c.glare_patch_p > 0.0 and c.difficulty > 0.0:
            has_glare = torch.rand(n, device=self.dev) < (c.glare_patch_p * c.difficulty)
            if has_glare.any():
                b_idx = torch.arange(RE.N_DEPTH, device=self.dev)[None, :]
                g_start = torch.randint(0, RE.N_DEPTH - 4, (n, 1), device=self.dev)
                g_width = torch.randint(4, 13, (n, 1), device=self.dev)
                g_mask = has_glare[:, None] & (b_idx >= g_start) & (b_idx < g_start + g_width)
                r = torch.where(g_mask, torch.full_like(r, float("inf")), r)

        sp = torch.rand_like(r) < speck_p[:, None]
        if sp.any():
            r = torch.where(sp, RE._u(r.numel(), 0.5, 4.0, self.dev).view_as(r), r)
        return r

    def priv_obs(self):
        """Return (N, 28) exact privileged simulator state in true body frame for asymmetric critic."""
        N, d = self.N, self.dev
        pr = torch.zeros(N, PRIV_DIM, device=d)
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)

        def to_b(x):
            return torch.stack([cy * x[:, 0] + sy * x[:, 1], -sy * x[:, 0] + cy * x[:, 1]], dim=1)

        # [0:2] True VIO position error (p - pe) in body frame
        pr[:, 0:2] = (to_b(self.p - self.pe) / 2.0).clamp(-3.0, 3.0)
        # [2] Yaw obs error
        pr[:, 2] = (self.yaw_obs_err / 0.1).clamp(-3.0, 3.0)
        # [3:5] OU velocity bias in body frame
        pr[:, 3:5] = (to_b(self.vel_bias) / 0.3).clamp(-3.0, 3.0)
        # [5:7] Total wind + gust disturbance in body frame
        pr[:, 5:7] = (to_b(self.wind + self.gust) / 5.0).clamp(-3.0, 3.0)
        # [7:11] True clearance, closing speed, and unit vector to nearest obstacle in body frame
        pr[:, 7] = self.last_clr.clamp(-0.5, 4.0) / 2.0
        pr[:, 8] = self.last_v_close.clamp(-3.0, 3.0) / 2.0
        pr[:, 9:11] = to_b(self.last_n_obs)

        # [11:14] True geodesic distance + finite-difference geodesic descent direction in body frame
        if self.geo is not None:
            phi_c = self._phi_geodesic()
            pr[:, 11] = phi_c.clamp(0.0, 25.0) / 10.0
            eps = 0.25
            p_orig = self.p
            self.p = p_orig + torch.tensor([eps, 0.0], device=d)
            px_p = self._phi_geodesic()
            self.p = p_orig + torch.tensor([-eps, 0.0], device=d)
            px_m = self._phi_geodesic()
            self.p = p_orig + torch.tensor([0.0, eps], device=d)
            py_p = self._phi_geodesic()
            self.p = p_orig + torch.tensor([0.0, -eps], device=d)
            py_m = self._phi_geodesic()
            self.p = p_orig
            grad = torch.stack([-(px_p - px_m) / (2.0 * eps), -(py_p - py_m) / (2.0 * eps)], dim=1)
            gn = grad.norm(dim=1, keepdim=True).clamp(min=1e-4)
            g_unit = grad / gn
            pr[:, 12:14] = to_b(g_unit)

        # [14:24] Exact moving bystander positions & velocities in body frame (2 x 5 floats)
        u = self.dyn_u[:, :, None]
        dyn_c = self.dyn_a * (1.0 - u) + self.dyn_b * u  # (N, 2, 2)
        for k in range(RE.K_DYN_MAX):
            off = 14 + 5 * k
            on_k = self.dyn_on[:, k].float()
            rel_p = to_b(dyn_c[:, k] - self.p)
            rel_v = to_b(self.dyn_v[:, k] - self.v)
            pr[:, off] = on_k
            pr[:, off + 1:off + 3] = (rel_p / 5.0).clamp(-3.0, 3.0) * on_k[:, None]
            pr[:, off + 3:off + 5] = (rel_v / 2.0).clamp(-3.0, 3.0) * on_k[:, None]

        # [24:28] Sensor / shield / low-table state flags
        pr[:, 24] = (self.lidar_drop_steps > 0).float()
        pr[:, 25] = self.lidar_drop_silent.float()
        pr[:, 26] = self.shield_on.float()
        pr[:, 27] = self.low_on.float()
        return pr

    def step(self, act):
        prev_clr = self.prev_clr.clone()
        self._in_step = True
        self._pre_reset_priv = None
        try:
            obs, rew, done, trunc, info = super(RDV5Env, self).step(act)
        finally:
            self._in_step = False
        # Discrete-time Control Barrier Function (CBF-RL) violation penalty:
        # h(x) = clr - d_safe; safe condition: h_now >= (1 - alpha) * h_prev
        c = self.c
        if c.w_cbf > 0.0:
            clr_now = self._step_clr
            h_prev = prev_clr - c.cbf_d_safe
            h_now = clr_now - c.cbf_d_safe
            v_cbf = ((1.0 - c.cbf_alpha) * h_prev - h_now).clamp(min=0.0)
            active = (clr_now < 1.15).float()
            rew = rew - c.w_cbf * active * (v_cbf * v_cbf)
        # Update prev_clr (for reset envs, reset_idx already set self.prev_clr[ei] inside super().step!)
        end = done | trunc
        if c.w_sh_dev > 0.0 and c.shield_train_p > 0.0:
            sh_dev = ((self.last_act - act.clamp(-1.0, 1.0)) ** 2).sum(dim=1)
            rew = rew - c.w_sh_dev * (self.shield_on & ~end).float() * sh_dev
        self.prev_clr = torch.where(end, self.prev_clr, self._step_clr)
        info["priv_obs"] = self.priv_obs()
        if self._pre_reset_priv is not None:
            info["final_priv_obs"] = self._pre_reset_priv
        return obs, rew, done, trunc, info
