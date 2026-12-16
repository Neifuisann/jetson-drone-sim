"""Vectorised training sim (torch, CPU or GPU): N drones, each in its own random layout.

What it models and why (docs/rl-policy.md):
  - The FC: ArduPilot GUIDED velocity control. The command is shaped (accel <= WP_ACC, jerk <=
    PSC_JERK_NE, time constant WP_ACC / PSC_JERK_NE as in AC_PosControl's shape_vel_accel), then
    a PI loop on velocity (PSC_NE_VEL_P / I) with the shaped accel as feed-forward, the lean
    limit (30 deg -> 5.7 m/s^2) and a first-order attitude lag. Constants from the SITL velocity-
    step flight (rl/fit_fc.py on logs/rl/sysid_*/sysid.csv), each randomised +-25 %.
  - Latency: the command reaches the FC 60-170 ms after the sensors saw the world (4-10 steps
    of the 60 Hz physics).
  - Estimate: position = truth + drift growing at 1-4 % of the distance flown (in a slowly
    turning direction) + a small heading error of the goal frame; velocity = truth + noise.
  - Wind 0-6 m/s with body drag 0.02-0.05 N/(m/s)^2 and gusts; mass 2.5-4 kg (drag and gusts act
    through it; the lean limit does not change).
  - Sensors: 2D ray casting in the horizontal slice at flight height. D430 depth: 128 rays over
    +-40 deg -> 32 bins (min), noise 0.0077 Z^2 m, holes (bin reads clear) and specks, nothing
    past 6 m. Lidar: 320 rays -> 32 sectors, 6 Hz, 2 cm noise, 8 m; off in 25 % of episodes.
Reward: progress towards the current goal (potential, via an approach point before a plane goal),
+3 per goal passed, +10 at the end, -10 for contact, -5 lost, -0.5 x (0.4 m - clearance)/0.4 per
step when closer, -0.005 |change of action|^2, -0.01 per step.
"""
import math

import numpy as np
import torch

from . import layouts as LY

OBS_DIM, ACT_DIM = 81, 2
VMAX_REF, GOAL_D_REF = 3.0, 10.0
DEPTH_MAX, DEPTH_HALF, N_DEPTH, DEPTH_RAYS = 6.0, 40.0, 32, 4
LIDAR_MAX, N_LIDAR, LIDAR_RAYS = 8.0, 32, 10
DRONE_R = 0.40
K_NEAR = 40
PAST = 1.0
DT = 1.0 / 15
SUB = 4
DTS = DT / SUB
G = 9.81
A_LEAN = G * math.tan(math.radians(30))

# FC model fitted by rl/fit_fc.py to the SITL velocity-step flight logs/rl/sysid_s1 (2026-11-23):
# rms 0.165 m/s on 93 s of 1-3 m/s steps and random commands (ArduPilot defaults: 0.281)
FC = dict(kp=2.3657, ki=2.3923, tau=0.369, acc=2.4397, jerk=5.6935, delay=0.0267, tilt_deg=30.0)
# Kakute H7 T810 PX4 parameters flown in log85_20000101_070920.ulg (2026-12-04):
# MPC_XY_VEL_P_ACC=1.8, MPC_XY_VEL_I_ACC=0.4, MPC_ACC_HOR=1.5, MPC_JERK_AUTO=2.0, MPC_TILTMAX_AIR=15 deg
FC_PX4 = dict(kp=1.80, ki=0.40, tau=0.24, acc=1.50, jerk=2.00, delay=0.033, tilt_deg=15.0, c_drag=0.0)
# Dec 14-15 Kakute H7 / PX4 v1.18 real-flight GPU SysID (rl/colab_sysid.py on log0, sess229, log13; 875.9 s air):
# Pooled T4 CUDA fit (rl/sysid_kakute_h7_20261215.json): 2.83x lower held-out log13 velocity RMS vs FC_PX4 (0.0381 vs 0.1080 m/s)
FC_PX4_REAL = dict(kp=2.2339, ki=0.1738, tau=0.1263, acc=1.9077, jerk=8.00, delay=0.0395, tilt_deg=15.0, c_drag=0.2345)
FC_PRESETS = {"ap": FC, "px4": FC_PX4, "px4_real": FC_PX4_REAL}


class Cfg(object):
    def __init__(self, **kw):
        self.n = 256
        self.device = "cpu"
        self.vmax_lo, self.vmax_hi, self.vmax_one_p = 1.0, 3.0, 0.3
        self.lat_lo, self.lat_hi = 4, 10          # 60 Hz steps: 67-167 ms
        self.drift_lo, self.drift_hi = 0.01, 0.04
        self.est_bias_hi, self.est_bias_p = 0.0, 0.35
        self.wind_hi, self.wind_p = 6.0, 0.7
        self.mass_lo, self.mass_hi = 2.5, 4.0
        self.lidar_p = 0.75
        self.rand_fc = 0.25
        self.hole_hi, self.speck_hi = 0.08, 0.01
        self.difficulty = 1.0                     # scales disturbances (curriculum)
        self.max_level = 4
        self.fc_preset = "ap"                     # "ap" | "px4" | "mixed"
        self.px4_p = 0.5
        self.rand_tilt = False
        self.fc = dict(FC)
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)
        if self.fc_preset in FC_PRESETS and "fc" not in kw:
            self.fc = dict(FC_PRESETS[self.fc_preset])


def _u(n, lo, hi, dev):
    return lo + (hi - lo) * torch.rand(n, device=dev)


class NavEnv(object):
    def __init__(self, pool, cfg, seed=0):
        self.c = cfg
        self.dev = torch.device(cfg.device)
        self.N = cfg.n
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)
        d = self.dev
        self.P = {k: torch.as_tensor(v, device=d) for k, v in pool.items()}
        self.n_pool = len(pool["nseg"])
        j = torch.arange(DEPTH_RAYS * N_DEPTH, device=d, dtype=torch.float32)
        self.depth_off = torch.deg2rad(DEPTH_HALF - (j + 0.5) * (2 * DEPTH_HALF / (DEPTH_RAYS * N_DEPTH)))
        j = torch.arange(LIDAR_RAYS * N_LIDAR, device=d, dtype=torch.float32)
        self.lidar_off = torch.deg2rad(-180.0 + (j + 0.5) * (360.0 / (LIDAR_RAYS * N_LIDAR)))
        N = self.N
        z2 = lambda: torch.zeros(N, 2, device=d)
        z1 = lambda: torch.zeros(N, device=d)
        self.p, self.v, self.vs, self.as_, self.I, self.aa = z2(), z2(), z2(), z2(), z2(), z2()
        self.pe, self.gust, self.wind = z2(), z2(), z2()
        self.yaw, self.yaw_obs_err, self.drift_rate, self.drift_dir = z1(), z1(), z1(), z1()
        self.kp, self.ki, self.tau, self.acc, self.jerk = z1(), z1(), z1(), z1(), z1()
        self.a_lean = torch.full((N,), A_LEAN, device=d)
        self.mass, self.cd, self.c_drag_lin, self.gust_sig, self.vmax = z1(), z1(), z1(), z1(), z1()
        self.hole_p, self.speck_p, self.lidar_acc = z1(), z1(), z1()
        self.lat = torch.zeros(N, dtype=torch.long, device=d)
        self.lidar_on = torch.zeros(N, dtype=torch.bool, device=d)
        self.qlen = cfg.lat_hi + 4
        self.cmdq = torch.zeros(N, self.qlen, 2, device=d)
        self.last_act = z2()
        self.lidar_bins = torch.full((N, N_LIDAR), float("inf"), device=d)
        self.lay = torch.zeros(N, dtype=torch.long, device=d)
        self.segs = torch.zeros(N, LY.K_MAX, 4, device=d)
        self.goals = torch.zeros(N, LY.G_MAX, 7, device=d)
        self.ngoal = torch.zeros(N, dtype=torch.long, device=d)
        self.gi = torch.zeros(N, dtype=torch.long, device=d)
        self.t = torch.zeros(N, dtype=torch.long, device=d)
        self.tlim = torch.zeros(N, dtype=torch.long, device=d)
        self.phi = z1()
        self.minclr = z1()
        self.dist_flown = z1()
        self.level_w = None
        self.fixed_layout = None  # eval: env i plays layout fixed_layout[i] once
        self.reset_all()

    # ------------------------------------------------------------------ reset
    def _pick_layouts(self, n):
        if self.fixed_layout is not None:
            return None
        lv = self.P["level"]
        ok = (lv <= self.c.max_level).nonzero().squeeze(1)
        return ok[torch.randint(len(ok), (n,), device=self.dev)]

    def reset_idx(self, idx, lay=None):
        n = len(idx)
        if n == 0:
            return
        c, d = self.c, self.dev
        if lay is None:
            lay = self._pick_layouts(n)
        self.lay[idx] = lay
        self.segs[idx] = self.P["segs"][lay]
        self.goals[idx] = self.P["goals"][lay]
        self.ngoal[idx] = self.P["ngoal"][lay].long()
        st = self.P["start"][lay]
        self.p[idx] = st
        self.pe[idx] = st
        for x in (self.v, self.vs, self.as_, self.I, self.aa, self.gust, self.last_act):
            x[idx] = 0.0
        self.cmdq[idx] = 0.0
        fixed = self.P["fixed"][lay]
        yaw = torch.where(fixed, self.P["heading"][lay] + torch.deg2rad(_u(n, -5, 5, d)), _u(n, -math.pi, math.pi, d))
        self.yaw[idx] = yaw
        D = c.difficulty
        self.yaw_obs_err[idx] = torch.deg2rad(_u(n, -1.5, 1.5, d)) * D
        self.drift_rate[idx] = _u(n, c.drift_lo, c.drift_hi, d) * D
        self.drift_dir[idx] = _u(n, -math.pi, math.pi, d)
        if c.est_bias_hi > 0 and D > 0:
            use_b = torch.rand(n, device=d) < c.est_bias_p
            bmag = _u(n, 0.25 * c.est_bias_hi, c.est_bias_hi, d) * D * use_b.float()
            bang = _u(n, -math.pi, math.pi, d)
            bias = torch.stack([bmag * torch.cos(bang), bmag * torch.sin(bang)], 1)
            gf = self.goals[idx, self.ngoal[idx] - 1, :2]
            clr_f = self._seg_dist(gf - bias, self.segs[idx]).min(1).values - DRONE_R
            bias = torch.where((clr_f >= 0.35)[:, None], bias, torch.zeros_like(bias))
            self.pe[idx] = st + bias
        r = c.rand_fc
        if c.fc_preset == "mixed":
            use_px4 = (torch.rand(n, device=d) < c.px4_p).float()
            lerp = lambda k: FC[k] * (1.0 - use_px4) + FC_PX4[k] * use_px4
            self.kp[idx] = lerp("kp") * _u(n, 1 - r, 1 + r, d)
            self.ki[idx] = lerp("ki") * _u(n, 1 - r, 1 + r, d)
            self.tau[idx] = lerp("tau") * _u(n, 1 - r, 1 + r, d)
            self.acc[idx] = lerp("acc") * _u(n, 1 - r, 1 + r, d)
            self.jerk[idx] = lerp("jerk") * _u(n, 1 - r, 1 + r, d)
            tdeg = FC["tilt_deg"] * (1.0 - use_px4) + FC_PX4["tilt_deg"] * use_px4
            if c.rand_tilt and r > 0:
                tdeg = tdeg * _u(n, 0.9, 1.1, d)
            self.a_lean[idx] = G * torch.tan(torch.deg2rad(tdeg.clamp(12.0, 35.0)))
            f_delay = 0.5 * (FC["delay"] + FC_PX4["delay"])
        else:
            f = c.fc
            self.kp[idx] = f["kp"] * _u(n, 1 - r, 1 + r, d)
            self.ki[idx] = f["ki"] * _u(n, 1 - r, 1 + r, d)
            self.tau[idx] = f["tau"] * _u(n, 1 - r, 1 + r, d)
            self.acc[idx] = f["acc"] * _u(n, 1 - r, 1 + r, d)
            self.jerk[idx] = f["jerk"] * _u(n, 1 - r, 1 + r, d)
            tdeg = f.get("tilt_deg", 30.0)
            if c.rand_tilt and r > 0:
                tdeg = tdeg * _u(n, 0.9, 1.1, d)
                self.a_lean[idx] = G * torch.tan(torch.deg2rad(tdeg.clamp(12.0, 35.0)))
            else:
                self.a_lean[idx] = G * math.tan(math.radians(tdeg))
            f_delay = f["delay"]
        self.mass[idx] = _u(n, c.mass_lo, c.mass_hi, d)
        self.cd[idx] = _u(n, 0.02, 0.05, d)
        cd_lin = float(c.fc.get("c_drag", 0.0)) if c.fc_preset != "mixed" else 0.0
        self.c_drag_lin[idx] = cd_lin * _u(n, max(0.0, 1 - r), 1 + r, d)
        wmag = _u(n, 0, c.wind_hi, d) * (torch.rand(n, device=d) < c.wind_p).float() * D
        wdir = _u(n, -math.pi, math.pi, d)
        self.wind[idx] = torch.stack([wmag * torch.cos(wdir), wmag * torch.sin(wdir)], 1)
        self.gust_sig[idx] = _u(n, 0, 0.3, d) * D
        vm = _u(n, c.vmax_lo, c.vmax_hi, d)
        vm = torch.where(torch.rand(n, device=d) < c.vmax_one_p, torch.full_like(vm, 1.0), vm)
        self.vmax[idx] = vm
        lat = torch.randint(c.lat_lo, c.lat_hi + 1, (n,), device=d)
        self.lat[idx] = torch.clamp(torch.round(c.lat_lo + (lat - c.lat_lo) * D).long() + int(round(f_delay / DTS)),
                                    0, self.qlen - 1)
        self.lidar_on[idx] = torch.rand(n, device=d) < c.lidar_p
        self.lidar_acc[idx] = torch.rand(n, device=d)
        self.hole_p[idx] = _u(n, 0, c.hole_hi, d) * D
        self.speck_p[idx] = _u(n, 0, c.speck_hi, d) * D
        self.gi[idx] = 0
        self.t[idx] = 0
        L = self.P["length"][lay]
        self.tlim[idx] = ((25.0 + 2.5 * L / vm) / DT).long()
        self.minclr[idx] = 1e3
        self.dist_flown[idx] = 0.0
        self.lidar_bins[idx] = float("inf")
        self.phi[idx] = self._phi(idx)
        self._lidar(idx, force=True)

    def reset_all(self):
        idx = torch.arange(self.N, device=self.dev)
        lay = None
        if self.fixed_layout is not None:
            lay = torch.as_tensor(self.fixed_layout, device=self.dev)
        self.reset_idx(idx, lay)
        return self.obs()

    # ------------------------------------------------------------------ geometry
    def _cur_goal(self, idx=None):
        gi = self.gi if idx is None else self.gi[idx]
        gl = self.goals if idx is None else self.goals[idx]
        gi = torch.minimum(gi, (self.ngoal if idx is None else self.ngoal[idx]) - 1)
        return gl[torch.arange(len(gi), device=self.dev), gi]

    def _phi(self, idx=None):
        """Potential: distance to go to the current goal, via its approach point for a plane goal."""
        g = self._cur_goal(idx)
        pe = self.pe if idx is None else self.pe[idx]
        gp, kind, n, hw, ap = g[:, :2], g[:, 2], g[:, 3:5], g[:, 5], g[:, 6]
        # aim 1 m past a plane goal (the approach point stays where it was): with the potential's
        # minimum on the plane itself the policies flew to each gate's centre and hovered just
        # short of it (local_easy_v2, 2026-11-23)
        gp = gp + n * PAST
        ap = ap + PAST
        rel = pe - gp
        along = (rel * n).sum(1)
        side = (-rel[:, 0] * n[:, 1] + rel[:, 1] * n[:, 0]).abs()
        c_in = gp + n * torch.minimum(torch.maximum(along, -ap), torch.zeros_like(along))[:, None]
        c_out = gp - n * ap[:, None]
        w = torch.clamp(side - hw, 0.0, 1.0)[:, None]
        cpt = c_in * (1 - w) + c_out * w
        phi_plane = (pe - cpt).norm(dim=1) + (cpt - gp).norm(dim=1)
        phi_pt = rel.norm(dim=1)
        return torch.where(kind == 1, phi_plane, phi_pt)

    def _raycast(self, p, ang, segs):
        """p (n,2), ang (n,R), segs (n,K,4) -> ranges (n,R), inf where nothing."""
        dx, dy = torch.cos(ang)[:, :, None], torch.sin(ang)[:, :, None]
        ax, ay = segs[:, None, :, 0], segs[:, None, :, 1]
        ex, ey = segs[:, None, :, 2] - ax, segs[:, None, :, 3] - ay
        wx, wy = ax - p[:, None, None, 0], ay - p[:, None, None, 1]
        den = dx * ey - dy * ex
        den = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
        t = (wx * ey - wy * ex) / den
        s = (wx * dy - wy * dx) / den
        ok = (t > 0) & (s >= 0) & (s <= 1)
        t = torch.where(ok, t, torch.full_like(t, float("inf")))
        return t.min(2).values

    @staticmethod
    def _seg_dist(p, S):
        a, b = S[:, :, :2], S[:, :, 2:]
        ab = b - a
        ap = p[:, None, :] - a
        t = ((ap * ab).sum(2) / (ab * ab).sum(2).clamp(min=1e-12)).clamp(0, 1)
        q = a + t[:, :, None] * ab
        return (p[:, None, :] - q).norm(dim=2)

    def _near(self, p, S, k=K_NEAR):
        """The k segments nearest to p (ray casting cost is N x rays x K: memory-bound on the GPU;
        at most 24 segments lie within 8 m in 300 layouts x 200 steps, so the nearest 40)."""
        d = self._seg_dist(p, S)
        i = d.topk(k, dim=1, largest=False).indices
        return torch.gather(S, 1, i[:, :, None].expand(-1, -1, 4))

    def _clearance_and_closing(self):
        a, b = self.segs[:, :, :2], self.segs[:, :, 2:]
        ab = b - a
        ap = self.p[:, None, :] - a
        t = ((ap * ab).sum(2) / (ab * ab).sum(2).clamp(min=1e-12)).clamp(0, 1)
        q = a + t[:, :, None] * ab
        diff = q - self.p[:, None, :]
        dist = diff.norm(dim=2)
        dmin, imin = dist.min(1)
        qmin = diff[torch.arange(self.N, device=self.dev), imin]
        v_close = ((qmin / dmin[:, None].clamp(min=1e-6)) * self.v).sum(1).clamp(min=0.0)
        return dmin - DRONE_R, v_close

    def _clearance(self):
        return self._seg_dist(self.p, self.segs).min(1).values - DRONE_R

    def _depth(self):
        ang = self.yaw[:, None] + self.depth_off[None, :]
        r = self._raycast(self.p, ang, self._near(self.p, self.segs)).view(self.N, N_DEPTH, DEPTH_RAYS).min(2).values
        r = r + torch.randn_like(r).clamp(-3, 3) * 0.0077 * torch.where(torch.isfinite(r), r * r, torch.zeros_like(r))
        r = r.clamp(min=0.2)
        hole = torch.rand_like(r) < self.hole_p[:, None]
        speck = torch.rand_like(r) < self.speck_p[:, None]
        r = torch.where(speck, 0.3 + 5.7 * torch.rand_like(r), r)
        r = torch.where(hole | (r > DEPTH_MAX), torch.full_like(r, float("inf")), r)
        return r

    def _lidar(self, idx=None, force=False):
        """6 Hz: update the sectors of the envs whose scan is due."""
        if idx is None:
            self.lidar_acc += 6.0 / 15.0
            due = (self.lidar_acc >= 1.0).nonzero().squeeze(1)
            self.lidar_acc[due] -= 1.0
        else:
            due = idx
        if len(due) == 0:
            return
        ang = self.yaw[due, None] + self.lidar_off[None, :]
        r = self._raycast(self.p[due], ang, self._near(self.p[due], self.segs[due])).view(len(due), N_LIDAR, LIDAR_RAYS).min(2).values
        r = r + 0.02 * torch.randn_like(r)
        r = torch.where(r > LIDAR_MAX, torch.full_like(r, float("inf")), r)
        self.lidar_bins[due] = r

    # ------------------------------------------------------------------ obs
    def obs(self, depth=None):
        N, d = self.N, self.dev
        if depth is None:
            depth = self._depth()
        o = torch.zeros(N, OBS_DIM, device=d)
        yaw_o = self.yaw + self.yaw_obs_err
        c, s = torch.cos(yaw_o), torch.sin(yaw_o)

        def to_h(x):  # navigation -> heading frame
            return torch.stack([c * x[:, 0] + s * x[:, 1], -s * x[:, 0] + c * x[:, 1]], 1)
        cv, sv = torch.cos(self.yaw), torch.sin(self.yaw)
        vb = torch.stack([cv * self.v[:, 0] + sv * self.v[:, 1], -sv * self.v[:, 0] + cv * self.v[:, 1]], 1)
        vb = vb + 0.05 * torch.randn_like(vb)
        o[:, 0:2] = (vb / VMAX_REF).clamp(-2, 2)
        ab = torch.stack([cv * self.aa[:, 0] + sv * self.aa[:, 1], -sv * self.aa[:, 0] + cv * self.aa[:, 1]], 1)
        roll = -torch.atan(ab[:, 1] / G) + 0.01 * torch.randn(N, device=d)
        pitch = -torch.atan(ab[:, 0] / G) + 0.01 * torch.randn(N, device=d)
        o[:, 2], o[:, 3] = roll / 0.5, pitch / 0.5
        ar = torch.arange(N, device=d)
        g1 = self._cur_goal()
        rel = to_h(g1[:, :2] - self.pe)
        dist = rel.norm(dim=1).clamp(min=1e-6)
        o[:, 4:6] = rel / dist[:, None]
        o[:, 6] = dist.clamp(max=GOAL_D_REF) / GOAL_D_REF
        plane = (g1[:, 2] == 1).float()[:, None]
        o[:, 7:9] = to_h(g1[:, 3:5]) * plane
        o[:, 9] = g1[:, 2]
        has2 = (self.gi + 1 < self.ngoal)
        g2 = self.goals[ar, torch.minimum(self.gi + 1, self.ngoal - 1)]
        rel2 = to_h(g2[:, :2] - self.pe)
        d2 = rel2.norm(dim=1).clamp(min=1e-6)
        h2 = has2.float()
        o[:, 10:12] = rel2 / d2[:, None] * h2[:, None]
        o[:, 12] = d2.clamp(max=GOAL_D_REF) / GOAL_D_REF * h2
        o[:, 13] = self.vmax / VMAX_REF
        o[:, 14:16] = self.last_act
        o[:, 16:48] = (depth / DEPTH_MAX).clamp(max=1.0)
        lb = (self.lidar_bins / LIDAR_MAX).clamp(max=1.0)
        on = self.lidar_on.float()[:, None]
        o[:, 48:80] = lb * on + (1 - on)
        o[:, 80] = on[:, 0]
        return o

    # ------------------------------------------------------------------ step
    def step(self, act):
        N, d, c = self.N, self.dev, self.c
        act = act.clamp(-1, 1)
        da = act - self.last_act
        cmd = act * self.vmax[:, None]
        nrm = cmd.norm(dim=1, keepdim=True)
        cmd = cmd * torch.clamp(self.vmax[:, None] / nrm.clamp(min=1e-6), max=1.0)
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        cmd_w = torch.stack([cy * cmd[:, 0] - sy * cmd[:, 1], sy * cmd[:, 0] + cy * cmd[:, 1]], 1)
        ar = torch.arange(N, device=d)
        p0 = self.p.clone()
        for _ in range(SUB):
            self.cmdq = torch.roll(self.cmdq, 1, dims=1)
            self.cmdq[:, 0] = cmd_w
            vc = self.cmdq[ar, self.lat]
            # AC_PosControl shape_vel_accel: accel towards the velocity error, kv = jerk / accel
            kv = (self.jerk / self.acc)[:, None]
            a_des = (vc - self.vs) * kv
            an = a_des.norm(dim=1, keepdim=True)
            a_des = a_des * torch.clamp(self.acc[:, None] / an.clamp(min=1e-6), max=1.0)
            dj = a_des - self.as_
            jn = dj.norm(dim=1, keepdim=True)
            jmax = (self.jerk * DTS)[:, None]
            self.as_ = self.as_ + dj * torch.clamp(jmax / jn.clamp(min=1e-9), max=1.0)
            self.vs = self.vs + self.as_ * DTS
            e = self.vs - self.v
            self.I = self.I + self.ki[:, None] * e * DTS
            In = self.I.norm(dim=1, keepdim=True)
            self.I = self.I * torch.clamp(3.0 / In.clamp(min=1e-9), max=1.0)
            a_cmd = self.as_ + self.kp[:, None] * e + self.I
            acn = a_cmd.norm(dim=1, keepdim=True)
            a_cmd = a_cmd * torch.clamp(self.a_lean[:, None] / acn.clamp(min=1e-9), max=1.0)
            self.aa = self.aa + (a_cmd - self.aa) * (DTS / self.tau)[:, None]
            air = self.wind - self.v
            drag = (self.cd / self.mass)[:, None] * air.norm(dim=1, keepdim=True) * air + self.c_drag_lin[:, None] * air
            self.gust = self.gust - self.gust * (DTS / 1.5) + self.gust_sig[:, None] * math.sqrt(2 * DTS / 1.5) * torch.randn(N, 2, device=d)
            self.v = self.v + (self.aa + drag + self.gust) * DTS
            self.p = self.p + self.v * DTS
        # estimate: drift in a slowly turning direction, rate x distance flown
        step_len = (self.p - p0).norm(dim=1)
        self.dist_flown += step_len
        self.drift_dir += 0.15 * torch.sqrt(step_len) * torch.randn(N, device=d)
        dd = torch.stack([torch.cos(self.drift_dir), torch.sin(self.drift_dir)], 1)
        self.pe = self.pe + (self.p - p0) + (self.drift_rate * step_len)[:, None] * dd
        self.t += 1
        self.last_act = act
        clr, v_close = self._clearance_and_closing()
        self.minclr = torch.minimum(self.minclr, clr)
        crash = clr < 0
        # goals (never award pass/success on a step that contacts an obstacle)
        passed = torch.zeros(N, device=d)
        success = torch.zeros(N, dtype=torch.bool, device=d)
        for _ in range(2):
            g = self._cur_goal()
            rel = self.pe - g[:, :2]
            kind, n, hw = g[:, 2], g[:, 3:5], g[:, 5]
            along = (rel * n).sum(1)
            side = (-rel[:, 0] * n[:, 1] + rel[:, 1] * n[:, 0]).abs()
            ok_plane = (kind == 1) & (along > 0) & (side < hw + 1.0) & ~crash
            ok_point = (kind == 0) & (rel.norm(dim=1) < 1.0) & ~crash
            fin = (kind == -1) & (rel.norm(dim=1) < 0.3) & (self.v.norm(dim=1) < 0.3) & ~crash
            success |= fin
            adv = (ok_plane | ok_point) & (self.gi < self.ngoal - 1)
            passed += adv.float()
            self.gi = self.gi + adv.long()
            if adv.any():
                ai = adv.nonzero().squeeze(1)
                self.phi[ai] = self._phi(ai)  # new goal: no jump in the potential
        phi = self._phi()
        prog = self.phi - phi
        self.phi = phi
        lost = phi > 40.0
        timeout = self.t >= self.tlim
        self._lidar()
        depth = self._depth()
        # the per-step costs must stay well below (crash penalty / episode length): with 0.05 |da|^2
        # the exploration noise alone cost ~0.07 per step, more than the progress at 1 m/s, and
        # crashing early paid better than flying 600 steps (local_easy, 2026-11-23: 0 % success)
        # and hovering must cost something: timeouts are bootstrapped, so with 0.002 per step and
        # -20 for contact the noisy policy found hovering in front of a gate better than risking
        # it (local_easy_v3). 0.01 x 600 steps = 6 < the contact penalty 10.
        a_eff = torch.minimum(self.acc, self.a_lean)
        t_lag = (self.lat.float() * DTS) + self.tau + 0.5 * a_eff / self.jerk
        d_hor = torch.clamp(1.1 * (v_close * t_lag + 0.5 * v_close * v_close / a_eff), min=0.60, max=3.20)
        m_close = ((d_hor - clr) / d_hor).clamp(0.0, 1.0)
        close_pen = 0.30 * (v_close - 0.20).clamp(min=0.0) * (m_close * m_close)
        clr_pen = 0.5 * ((0.50 - clr) / 0.50).clamp(0.0, 1.0) ** 2
        rew = (prog + 3.0 * passed + 10.0 * success.float() - 10.0 * crash.float() - 5.0 * lost.float()
               - clr_pen - close_pen - 0.005 * (da * da).sum(1) - 0.01)
        done = success | crash | lost
        trunc = timeout & ~done
        info = {"success": success, "crash": crash, "lost": lost, "timeout": trunc,
                "minclr": self.minclr.clone(), "t": self.t.clone(), "lay": self.lay.clone(),
                "gi": self.gi.clone(), "true_err": (self.p - self._cur_goal()[:, :2]).norm(dim=1),
                "vmax": self.vmax.clone(), "lidar": self.lidar_on.clone(), "dist": self.dist_flown.clone(),
                "est_err": (self.pe - self.p).norm(dim=1)}
        end = done | trunc
        obs = self.obs(depth)
        if end.any():
            info["final_obs"] = obs.clone()
            ei = end.nonzero().squeeze(1)
            if self.fixed_layout is None:
                self.reset_idx(ei)
                obs[ei] = self.obs()[ei]
        return obs, rew, done, trunc, info
