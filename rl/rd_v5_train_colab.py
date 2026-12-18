#!/usr/bin/env python3
"""Wave-4 Colab GPU Trainer: Recurrent GRU-128 + Unbiased Asymmetric Privileged Critic + CBF-RL.

Implements SOTA partially-observable indoor drone navigation RL (`v5`):
  1. Compact Recurrent GRU-128 Actor (`81 -> 128 -> GRU(128) -> skip[256] -> 128 -> 2`):
     - Same 81-dim observation contract as `rl/general_nav_policy.npz`.
     - Retains short-term temporal memory across 0.8-2.2 s lidar blackouts, moving bystander
       velocity tracks, S-bend corridor branching, and D430 3D-vFOV close blind zones.
     - Pure-NumPy Python 3.6.9 inference (`rl/rd_v5_policy_np.py`) runs in < 0.15 ms laptop /
       < 1.1 ms Jetson Nano.
  2. Unbiased Asymmetric Privileged Critic (`V(obs_81, h_actor_128.detach(), priv_28)`):
     - Combines actor belief state `h_t` (unbiased POMDP value baseline, Baisero & Amato
       AAMAS 2022, arXiv:2105.11674) with 28-dim exact simulator state (true VIO drift,
       wind+gust, nearest-obstacle normal & SDF, geodesic gradient, bystander velocities;
       Pinto et al. RSS 2018, arXiv:1710.06542).
  3. Exact CleanRL / RL-Games Truncated BPTT (H=32 = 1.60 s chunks, env-axis minibatching,
     detached chunk-start hidden state `H0`, exact mid-chunk reset masking).
  4. 3D-vFOV Sub-Lidar Low Tables (`RDV5Env`) + Discrete-Time CBF-RL Safety Shaping +
     Rollout Safety Filtering (`--shield-train-p 0.35`, CBF-RL ICRA 2025).

Usage via rl/colab_run.py:
  python3 rl/colab_run.py --gpu auto --session rd-nav-v5-gru \
    --script rd_v5_train_colab.py \
    --data rl/rd_env.py --data rl/rd_v5_gru_env.py --data rl/rd_v5_policy_np.py \
    --data rl/sysid_kakute_h7_20261215.json \
    --data rl/general_nav_policy.npz \
    --data rl/runs/2026-12-17_colab_rd/staging/rd_v4_400m.npz \
    --out rl/runs/2026-12-17_colab_rd/run_v5_gru -- --steps 250000000
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, "/content/rl_work/data", "/content/rl_work/src"):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from rlnav import evaluate as EV  # noqa: E402
from rlnav import general_layouts as GL  # noqa: E402
from rlnav.ppo import RunningNorm  # noqa: E402
import rd_env as RE  # noqa: E402
import rd_v5_gru_env as RV5  # noqa: E402
import rd_v5_policy_np as V5NP  # noqa: E402


def _ortho(layer, gain=math.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class RecurrentAsymActorCritic(nn.Module):
    """Recurrent GRU-128 actor with skip-residual head + Unbiased Asymmetric Privileged Critic."""

    def __init__(self, obs_dim=81, priv_dim=28, enc_dim=128, gru_dim=128, head_dim=128, act_dim=2):
        super(RecurrentAsymActorCritic, self).__init__()
        self.obs_dim = obs_dim
        self.priv_dim = priv_dim
        self.enc_dim = enc_dim
        self.gru_dim = gru_dim
        self.head_dim = head_dim
        self.act_dim = act_dim

        self.enc = _ortho(nn.Linear(obs_dim, enc_dim))
        self.gru = nn.GRUCell(enc_dim, gru_dim)
        nn.init.xavier_uniform_(self.gru.weight_ih)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)
        self.head0 = _ortho(nn.Linear(enc_dim + gru_dim, head_dim))
        self.head1 = _ortho(nn.Linear(head_dim, act_dim), gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

        v_in = obs_dim + gru_dim + priv_dim
        self.v_net = nn.Sequential(
            _ortho(nn.Linear(v_in, 256)), nn.Tanh(),
            _ortho(nn.Linear(256, 256)), nn.Tanh(),
            _ortho(nn.Linear(256, 1), gain=1.0),
        )

    def step_one(self, x_obs, h_prev, x_priv=None):
        e = torch.tanh(self.enc(x_obs))
        h = self.gru(e, h_prev)
        eh = torch.cat([e, h], dim=-1)
        mu = self.head1(torch.tanh(self.head0(eh)))
        v = None
        if x_priv is not None:
            v = self.v_net(torch.cat([x_obs, h.detach(), x_priv], dim=-1)).squeeze(-1)
        return mu, h, v

    def eval_seq(self, O_seq, PR_seq, D_prev_seq, h0):
        """Vectorized TBPTT forward pass over chunk (H, B, ...)."""
        H = O_seq.shape[0]
        E = torch.tanh(self.enc(O_seq))  # (H, B, enc_dim)
        h = h0
        hs = []
        for k in range(H):
            if k > 0:
                h = h * (1.0 - D_prev_seq[k].unsqueeze(-1))
            h = self.gru(E[k], h)
            hs.append(h)
        Hs = torch.stack(hs, dim=0)  # (H, B, gru_dim)
        EH = torch.cat([E, Hs], dim=-1)
        mu = self.head1(torch.tanh(self.head0(EH)))  # (H, B, 2)
        v = self.v_net(torch.cat([O_seq, Hs.detach(), PR_seq], dim=-1)).squeeze(-1)  # (H, B)
        return mu, v


class StatefulActorRunner(object):
    """Wraps RecurrentAsymActorCritic for deterministic batched GPU evaluation (compatible with SafetyShield)."""

    def __init__(self, ac, norm, n, device):
        self.ac = ac
        self.norm = norm
        self.h = torch.zeros(n, ac.gru_dim, device=device)

    def __call__(self, obs):
        x = self.norm(obs)
        mu, self.h, _ = self.ac.step_one(x, self.h, None)
        return mu.clamp(-1.0, 1.0)


def eval_nav_gpu_fast(fn_factory, pool, vmax, lidar, device, seed, cfg_kw):
    from rlnav.env import Cfg as NavCfg, DT as NAV_DT, NavEnv
    n = len(pool["nseg"])
    c = NavCfg(n=n, device=device, **(cfg_kw or {}))
    env = NavEnv.__new__(NavEnv)
    env.fixed_layout = np.arange(n)
    NavEnv.__init__(env, pool, c, seed=seed)
    env.fixed_layout = np.arange(n)
    env.reset_all()
    env.vmax[:] = vmax
    env.lidar_on[:] = lidar
    L = env.P["length"].float()
    env.tlim[:] = ((25.0 + 2.5 * L / vmax) / NAV_DT).long()

    fn = fn_factory(n)
    dev = env.dev
    obs = env.obs()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    out_succ = torch.zeros(n, dtype=torch.bool, device=dev)
    out_crash = torch.zeros(n, dtype=torch.bool, device=dev)
    out_lost = torch.zeros(n, dtype=torch.bool, device=dev)
    out_to = torch.zeros(n, dtype=torch.bool, device=dev)
    out_minclr = torch.zeros(n, dtype=torch.float32, device=dev)

    steps = 0
    while steps < 20000:
        if (steps & 15) == 0 and not alive.any():
            break
        with torch.no_grad():
            a = fn(obs)
        a = torch.where(alive[:, None], a, torch.zeros_like(a))
        obs, _, done, trunc, info = env.step(a)
        steps += 1
        end = (done | trunc) & alive
        out_succ = torch.where(end, info["success"], out_succ)
        out_crash = torch.where(end, info["crash"], out_crash)
        out_lost = torch.where(end, info["lost"], out_lost)
        out_to = torch.where(end, info["timeout"], out_to)
        out_minclr = torch.where(end, info["minclr"], out_minclr)
        alive = alive & ~end
    return _summarize_eval(out_succ, out_crash, out_lost, out_to, out_minclr, pool, GL.FAMILY_NAMES)


def eval_rd_gpu_fast(fn_factory, pool, vmax, lidar, device, seed, cfg_kw, use_v5_env=False):
    n = len(pool["nseg"])
    kw = dict(cfg_kw or {})
    kw["use_geodesic"] = False
    if use_v5_env:
        c = RV5.RDV5Cfg(n=n, device=device, **kw)
        env = RV5.RDV5Env.__new__(RV5.RDV5Env)
        env.fixed_layout = np.arange(n)
        RV5.RDV5Env.__init__(env, pool, c, seed=seed, geo_fields=None)
    else:
        c = RE.RDCfg(n=n, device=device, **kw)
        env = RE.RDEnv.__new__(RE.RDEnv)
        env.fixed_layout = np.arange(n)
        RE.RDEnv.__init__(env, pool, c, seed=seed, geo_fields=None)
    env.fixed_layout = np.arange(n)
    env.reset_all()
    env.vmax[:] = vmax
    env.lidar_on[:] = lidar
    L = env.P["length"].float()
    env.tlim[:] = ((28.0 + 2.8 * L / vmax) / RE.DT).long()

    fn = fn_factory(n)
    dev = env.dev
    obs = env.obs()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    out_succ = torch.zeros(n, dtype=torch.bool, device=dev)
    out_crash = torch.zeros(n, dtype=torch.bool, device=dev)
    out_lost = torch.zeros(n, dtype=torch.bool, device=dev)
    out_to = torch.zeros(n, dtype=torch.bool, device=dev)
    out_minclr = torch.zeros(n, dtype=torch.float32, device=dev)

    steps = 0
    while steps < 20000:
        if (steps & 15) == 0 and not alive.any():
            break
        with torch.no_grad():
            a = fn(obs)
        a = torch.where(alive[:, None], a, torch.zeros_like(a))
        obs, _, done, trunc, info = env.step(a)
        steps += 1
        end = (done | trunc) & alive
        out_succ = torch.where(end, info["success"], out_succ)
        out_crash = torch.where(end, info["crash"], out_crash)
        out_lost = torch.where(end, info["lost"], out_lost)
        out_to = torch.where(end, info["timeout"], out_to)
        out_minclr = torch.where(end, info["minclr"], out_minclr)
        alive = alive & ~end
    return _summarize_eval(out_succ, out_crash, out_lost, out_to, out_minclr, pool, RE.RD_FAMILY_NAMES)


def _summarize_eval(out_succ, out_crash, out_lost, out_to, out_minclr, pool, family_names):
    succ = out_succ.cpu().numpy()
    crash = out_crash.cpu().numpy()
    lost = out_lost.cpu().numpy()
    to = out_to.cpu().numpy()
    mclr = out_minclr.cpu().numpy()
    mclr_s = mclr[succ]
    fam = np.asarray(pool["family"]) if "family" in pool else np.full(len(succ), -1)
    by_fam = {}
    for fi, fname in enumerate(family_names):
        mask = fam == fi
        if np.any(mask):
            by_fam[fname] = {
                "n": int(mask.sum()),
                "success": round(float(succ[mask].mean()), 4),
                "crash": round(float(crash[mask].mean()), 4),
                "timeout": round(float(to[mask].mean()), 4),
            }
    return {
        "n": int(len(succ)),
        "success": round(float(succ.mean()), 4),
        "crash": round(float(crash.mean()), 4),
        "lost": round(float(lost.mean()), 4),
        "timeout": round(float(to.mean()), 4),
        "minclr_med_success": round(float(np.median(mclr_s)), 4) if mclr_s.size else float("nan"),
        "minclr_p10_success": round(float(np.percentile(mclr_s, 10)), 4) if mclr_s.size else float("nan"),
        "by_family": by_fam,
    }


def eval_policy_full(raw_factory, epool_gen, epool_rd, fc, device, full_shield_sweep=False):
    base_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=2.5, wind_p=0.5, drift_lo=0.01, drift_hi=0.04)
    drift_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=3.5, wind_p=0.7,
                    est_bias_hi=0.80, est_bias_p=1.0, drift_lo=0.02, drift_hi=0.06)
    sh92_f = lambda n: RE.make_exact_shielded_policy(raw_factory(n), hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80, repulse_speed=0.21)
    sh80_f = lambda n: RE.make_exact_shielded_policy(raw_factory(n), hard_standoff=0.80, soft_inflation=1.45, brake_gain=0.85, repulse_speed=0.20)
    sh72_f = lambda n: RE.make_exact_shielded_policy(raw_factory(n), hard_standoff=0.72, soft_inflation=1.35, brake_gain=0.88, repulse_speed=0.18)

    out = {}
    out["v1_lidar"] = eval_nav_gpu_fast(raw_factory, epool_gen, 1.0, True, device, 5, base_kw)
    out["v1_drift"] = eval_nav_gpu_fast(raw_factory, epool_gen, 1.0, True, device, 6, drift_kw)
    out["v07_rth"] = eval_nav_gpu_fast(raw_factory, epool_gen, 0.7, True, device, 7, drift_kw)
    out["v1_depth"] = eval_nav_gpu_fast(raw_factory, epool_gen, 1.0, False, device, 8, base_kw)
    print("[rd_v5:eval] gen_raw done: v1=%.3f/%.3f drift=%.3f/%.3f rth=%.3f/%.3f depth=%.3f/%.3f" % (
        out["v1_lidar"]["success"], out["v1_lidar"]["crash"], out["v1_drift"]["success"], out["v1_drift"]["crash"],
        out["v07_rth"]["success"], out["v07_rth"]["crash"], out["v1_depth"]["success"], out["v1_depth"]["crash"]), flush=True)
    out["v1_lidar_sh92"] = eval_nav_gpu_fast(sh92_f, epool_gen, 1.0, True, device, 5, base_kw)
    out["v1_drift_sh92"] = eval_nav_gpu_fast(sh92_f, epool_gen, 1.0, True, device, 6, drift_kw)
    out["v07_rth_sh92"] = eval_nav_gpu_fast(sh92_f, epool_gen, 0.7, True, device, 7, drift_kw)
    print("[rd_v5:eval] gen_sh92 done: v1=%.3f/%.3f drift=%.3f/%.3f rth=%.3f/%.3f" % (
        out["v1_lidar_sh92"]["success"], out["v1_lidar_sh92"]["crash"],
        out["v1_drift_sh92"]["success"], out["v1_drift_sh92"]["crash"],
        out["v07_rth_sh92"]["success"], out["v07_rth_sh92"]["crash"]), flush=True)
    if full_shield_sweep:
        out["v1_lidar_sh80"] = eval_nav_gpu_fast(sh80_f, epool_gen, 1.0, True, device, 5, base_kw)
        out["v1_drift_sh80"] = eval_nav_gpu_fast(sh80_f, epool_gen, 1.0, True, device, 6, drift_kw)
        out["v1_lidar_sh72"] = eval_nav_gpu_fast(sh72_f, epool_gen, 1.0, True, device, 5, base_kw)
        out["v1_drift_sh72"] = eval_nav_gpu_fast(sh72_f, epool_gen, 1.0, True, device, 6, drift_kw)
        print("[rd_v5:eval] gen_sh80/72 done: sh80=%.3f/%.3f sh72=%.3f/%.3f" % (
            out["v1_lidar_sh80"]["success"], out["v1_lidar_sh80"]["crash"],
            out["v1_lidar_sh72"]["success"], out["v1_lidar_sh72"]["crash"]), flush=True)

    byst_kw = dict(fc=fc, wind_hi=3.0, wind_p=0.6, est_bias_hi=0.60, est_bias_p=0.6,
                   drift_lo=0.01, drift_hi=0.05, dyn_p=1.0, dyn_v_lo=0.45, dyn_v_hi=1.25,
                   lidar_drop_p=0.0, glare_patch_p=0.04, vel_bias_sig=0.04, relock_jump_p=0.0)
    blackout_kw = dict(fc=fc, wind_hi=3.5, wind_p=0.65, est_bias_hi=0.80, est_bias_p=0.8,
                       drift_lo=0.02, drift_hi=0.06, dyn_p=0.0,
                       lidar_drop_p=0.014, lidar_drop_min_s=0.8, lidar_drop_max_s=2.2,
                       glare_patch_p=0.10, vel_bias_sig=0.08, relock_jump_p=0.004,
                       yaw_err_deg=3.0, cam_pitch_lo_deg=-11.5, cam_pitch_hi_deg=-10.0)
    extreme_kw = dict(fc=fc, wind_hi=4.0, wind_p=0.75, gust_hi=0.40, est_bias_hi=0.85, est_bias_p=1.0,
                      drift_lo=0.02, drift_hi=0.06, yaw_err_deg=3.0, dyn_p=0.85, dyn_v_lo=0.45, dyn_v_hi=1.25,
                      lidar_drop_p=0.014, lidar_drop_min_s=0.8, lidar_drop_max_s=2.2,
                      glare_patch_p=0.10, vel_bias_sig=0.08, relock_jump_p=0.004,
                      cam_pitch_lo_deg=-11.5, cam_pitch_hi_deg=-10.0)
    low_table_kw = dict(fc=fc, wind_hi=2.8, wind_p=0.5, est_bias_hi=0.50, est_bias_p=0.5,
                        drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.04,
                        vel_bias_sig=0.03, relock_jump_p=0.0, low_table_p=1.0)

    out["rd_bystanders"] = eval_rd_gpu_fast(raw_factory, epool_rd, 1.0, True, device, 21, byst_kw)
    out["rd_bystanders_sh92"] = eval_rd_gpu_fast(sh92_f, epool_rd, 1.0, True, device, 21, byst_kw)
    out["rd_blackouts"] = eval_rd_gpu_fast(raw_factory, epool_rd, 1.0, True, device, 22, blackout_kw)
    print("[rd_v5:eval] rd_byst/black done: byst=%.3f/%.3f black=%.3f/%.3f" % (
        out["rd_bystanders"]["success"], out["rd_bystanders"]["crash"],
        out["rd_blackouts"]["success"], out["rd_blackouts"]["crash"]), flush=True)
    out["rd_extreme"] = eval_rd_gpu_fast(raw_factory, epool_rd, 1.0, True, device, 23, extreme_kw)
    out["rd_extreme_sh92"] = eval_rd_gpu_fast(sh92_f, epool_rd, 1.0, True, device, 23, extreme_kw)
    out["rd_low_tables_vfov"] = eval_rd_gpu_fast(raw_factory, epool_rd, 1.0, True, device, 24, low_table_kw, use_v5_env=True)
    out["rd_low_tables_vfov_sh92"] = eval_rd_gpu_fast(sh92_f, epool_rd, 1.0, True, device, 24, low_table_kw, use_v5_env=True)
    print("[rd_v5:eval] rd_ext/lowtbl done: ext=%.3f/%.3f lowtbl=%.3f/%.3f lowtbl_sh92=%.3f/%.3f" % (
        out["rd_extreme"]["success"], out["rd_extreme"]["crash"],
        out["rd_low_tables_vfov"]["success"], out["rd_low_tables_vfov"]["crash"],
        out["rd_low_tables_vfov_sh92"]["success"], out["rd_low_tables_vfov_sh92"]["crash"]), flush=True)
    return out


def composite_score(r):
    """Same composite score as v2..v4 for direct apples-to-apples comparison."""
    def term(k, w_c=1.6):
        return r[k]["success"] - w_c * r[k]["crash"]
    p10_bonus = 0.08 * min(0.5, r["v1_lidar"].get("minclr_p10_success", 0.0) or 0.0)
    return float(
        0.22 * term("v1_lidar", 1.8)
        + 0.18 * term("v1_drift", 1.8)
        + 0.14 * term("v07_rth", 1.8)
        + 0.16 * term("v1_lidar_sh92", 2.0)
        + 0.10 * term("v1_drift_sh92", 2.0)
        + 0.06 * term("v1_depth", 0.7)
        + 0.07 * term("rd_bystanders", 1.2)
        + 0.07 * term("rd_extreme", 1.2)
        + p10_bonus
    )


class RecurrentAsymPPO(object):
    """GPU-native Recurrent Asymmetric PPO with CleanRL/RL-Games TBPTT."""

    def __init__(self, env, enc_dim=128, gru_dim=128, head_dim=128, lr=3.5e-4, horizon=32,
                 epochs=4, minibatches=8, gamma=0.99, lam=0.95, clip=0.2, vf_coef=0.5,
                 ent_coef=0.0025, ent_final=0.0003, max_grad=0.5, device="cuda"):
        self.env = env
        self.dev = torch.device(device)
        self.ac = RecurrentAsymActorCritic(RE.OBS_DIM, RV5.PRIV_DIM, enc_dim, gru_dim, head_dim, RE.ACT_DIM).to(self.dev)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=lr, eps=1e-5)
        self.lr0 = lr
        self.norm = RunningNorm(RE.OBS_DIM, self.dev)
        self.h_len, self.epochs, self.mb = horizon, epochs, minibatches
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.vf_coef, self.ent0, self.ent1, self.max_grad = vf_coef, ent_coef, ent_final, max_grad
        self.obs = env.reset_all()
        self.priv = env.priv_obs()
        self.h = torch.zeros(env.N, gru_dim, device=self.dev)
        self.steps = 0
        self.last_ret = 0.0
        self.last_ep = {}

    def collect(self):
        N, H, d = self.env.N, self.h_len, self.dev
        O = torch.empty(H, N, RE.OBS_DIM, device=d)
        PR = torch.empty(H, N, RV5.PRIV_DIM, device=d)
        A = torch.empty(H, N, RE.ACT_DIM, device=d)
        LP = torch.empty(H, N, device=d)
        R = torch.empty(H, N, device=d)
        D = torch.empty(H, N, device=d)
        D_prev = torch.zeros(H, N, device=d)
        V = torch.empty(H + 1, N, device=d)
        H0 = self.h.detach().clone()

        ep_n = torch.zeros((), device=d)
        ep_succ = torch.zeros((), device=d)
        ep_crash = torch.zeros((), device=d)
        ep_lost = torch.zeros((), device=d)
        ep_to = torch.zeros((), device=d)
        ep_clr = torch.zeros((), device=d)
        ep_len = torch.zeros((), device=d)

        self.norm.update(self.obs)
        prev_end = torch.zeros(N, device=d)
        for k in range(H):
            D_prev[k] = prev_end
            with torch.no_grad():
                x = self.norm(self.obs)
                mu, h_new, v = self.ac.step_one(x, self.h, self.priv)
                std = self.ac.log_std.exp().clamp(0.05, 1.0)
                dist = torch.distributions.Normal(mu, std)
                a = dist.sample()
                lp = dist.log_prob(a).sum(-1)
            O[k], PR[k], A[k], LP[k], V[k] = x, self.priv, a, lp, v
            obs, rew, done, trunc, info = self.env.step(a)
            if trunc.any():
                with torch.no_grad():
                    f_priv = info.get("final_priv_obs", info["priv_obs"])
                    _, _, vt = self.ac.step_one(self.norm(info["final_obs"]), h_new, f_priv)
                rew = rew + self.gamma * vt * trunc.float()
            end = done | trunc
            R[k], D[k] = rew, end.float()
            if end.any():
                ef = end.float()
                ep_n = ep_n + ef.sum()
                ep_succ = ep_succ + (info["success"] & end).float().sum()
                ep_crash = ep_crash + (info["crash"] & end).float().sum()
                ep_lost = ep_lost + (info["lost"] & end).float().sum()
                ep_to = ep_to + (info["timeout"] & end).float().sum()
                ep_clr = ep_clr + (info["minclr"] * ef).sum()
                ep_len = ep_len + (info["t"].float() * ef).sum()
            self.h = torch.where(end[:, None], torch.zeros_like(h_new), h_new)
            self.obs = obs
            self.priv = info["priv_obs"]
            prev_end = end.float()
            if k == 16:
                self.norm.update(obs)

        with torch.no_grad():
            _, _, V[H] = self.ac.step_one(self.norm(self.obs), self.h, self.priv)

        adv = torch.empty(H, N, device=d)
        last = torch.zeros(N, device=d)
        for k in reversed(range(H)):
            nonterm = 1.0 - D[k]
            delta = R[k] + self.gamma * V[k + 1] * nonterm - V[k]
            last = delta + self.gamma * self.lam * nonterm * last
            adv[k] = last
        ret = adv + V[:H]
        self.steps += N * H
        self.last_ret = float(R.mean().item())

        stats_cpu = torch.stack([ep_n, ep_succ, ep_crash, ep_lost, ep_to, ep_clr, ep_len]).cpu().tolist()
        n_e = stats_cpu[0]
        if n_e > 0:
            self.last_ep = {
                "n_ep": int(round(n_e)),
                "success": stats_cpu[1] / n_e,
                "crash": stats_cpu[2] / n_e,
                "lost": stats_cpu[3] / n_e,
                "timeout": stats_cpu[4] / n_e,
                "minclr": stats_cpu[5] / n_e,
                "ep_len": stats_cpu[6] / n_e,
            }
        else:
            self.last_ep = {"n_ep": 0, "success": "", "crash": "", "lost": "", "timeout": "", "minclr": "", "ep_len": ""}
        return O, PR, A, LP, adv, ret, D_prev, H0

    def update(self, frac):
        O, PR, A, LP, adv, ret, D_prev, H0 = self.collect()
        N = self.env.N
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        lr = self.lr0 * (0.08 + 0.46 * (1.0 + math.cos(math.pi * min(1.0, frac))))
        ent_c = self.ent0 + (self.ent1 - self.ent0) * min(1.0, frac)
        for g in self.opt.param_groups:
            g["lr"] = lr

        mb_n = max(1, N // self.mb)
        pl, vl, kl_s, cf_s, nb = 0.0, 0.0, 0.0, 0.0, 0
        for _ in range(self.epochs):
            perm = torch.randperm(N, device=self.dev)
            for s in range(0, N, mb_n):
                j = perm[s:s + mb_n]
                mu, v = self.ac.eval_seq(O[:, j], PR[:, j], D_prev[:, j], H0[j])
                std = self.ac.log_std.exp().clamp(0.05, 1.0)
                dist = torch.distributions.Normal(mu, std)
                lp = dist.log_prob(A[:, j]).sum(-1)
                ent = dist.entropy().sum(-1).mean()
                ratio = (lp - LP[:, j]).exp()
                aj = adv[:, j]
                l1 = ratio * aj
                l2 = ratio.clamp(1.0 - self.clip, 1.0 + self.clip) * aj
                pi_loss = -torch.minimum(l1, l2).mean()
                v_loss = 0.5 * (v - ret[:, j]).pow(2).mean()
                loss = pi_loss + self.vf_coef * v_loss - ent_c * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad)
                self.opt.step()
                with torch.no_grad():
                    kl = (LP[:, j] - lp).mean().item()
                    cf = ((ratio - 1.0).abs() > self.clip).float().mean().item()
                pl += pi_loss.item()
                vl += v_loss.item()
                kl_s += kl
                cf_s += cf
                nb += 1
        return {
            "pi_loss": pl / nb,
            "v_loss": vl / nb,
            "kl": kl_s / nb,
            "clipfrac": cf_s / nb,
            "std": float(self.ac.log_std.exp().mean().item()),
            "lr": lr,
        }

    def policy_factory(self):
        return lambda n: StatefulActorRunner(self.ac, self.norm, n, self.dev)

    def state(self):
        return {
            "arch": "gru_v5",
            "ac": {k: v.detach().cpu().clone() for k, v in self.ac.state_dict().items()},
            "norm_mean": self.norm.mean.detach().cpu().clone(),
            "norm_var": self.norm.var.detach().cpu().clone(),
            "norm_count": float(self.norm.count),
            "steps": int(self.steps),
            "enc_dim": int(self.ac.enc_dim),
            "gru_dim": int(self.ac.gru_dim),
            "head_dim": int(self.ac.head_dim),
        }

    def load(self, ck):
        self.ac.load_state_dict({k: v.to(self.dev) for k, v in ck["ac"].items()})
        self.norm.mean = ck["norm_mean"].to(self.dev)
        self.norm.var = ck["norm_var"].to(self.dev)
        self.norm.count = float(ck["norm_count"])
        self.steps = int(ck.get("steps", 0))


def export_v5_npz(ck, out_path, meta=""):
    sd = ck["ac"]
    mean = ck["norm_mean"].numpy().astype(np.float32)
    std = np.maximum(np.sqrt(np.maximum(ck["norm_var"].numpy(), 0.0)).astype(np.float32), 0.25)
    np.savez(
        out_path,
        arch=np.array("gru_v5"),
        obs_mean=mean,
        obs_std=std,
        enc_w=sd["enc.weight"].numpy().astype(np.float32),
        enc_b=sd["enc.bias"].numpy().astype(np.float32),
        gru_w_ih=sd["gru.weight_ih"].numpy().astype(np.float32),
        gru_b_ih=sd["gru.bias_ih"].numpy().astype(np.float32),
        gru_w_hh=sd["gru.weight_hh"].numpy().astype(np.float32),
        gru_b_hh=sd["gru.bias_hh"].numpy().astype(np.float32),
        head_w0=sd["head0.weight"].numpy().astype(np.float32),
        head_b0=sd["head0.bias"].numpy().astype(np.float32),
        head_w1=sd["head1.weight"].numpy().astype(np.float32),
        head_b1=sd["head1.bias"].numpy().astype(np.float32),
        meta=np.array(meta),
    )


def verify_v5_numpy_parity(ck, npz_path):
    """Verify 64-step recurrent sequence parity between PyTorch and `rd_v5_policy_np.RecurrentPolicyNP`."""
    ac = RecurrentAsymActorCritic(
        RE.OBS_DIM, RV5.PRIV_DIM, ck["enc_dim"], ck["gru_dim"], ck["head_dim"], RE.ACT_DIM
    )
    ac.load_state_dict(ck["ac"])
    ac.eval()
    norm = RunningNorm(RE.OBS_DIM, torch.device("cpu"))
    norm.mean = ck["norm_mean"].clone()
    norm.var = ck["norm_var"].clone()
    norm.count = float(ck["norm_count"])

    pol_np = V5NP.RecurrentPolicyNP(npz_path)
    pol_np.reset()
    rng = np.random.default_rng(20261217)
    seq = rng.normal(0.0, 2.5, size=(64, RE.OBS_DIM)).astype(np.float32)

    h_t = torch.zeros(1, ck["gru_dim"])
    max_err = 0.0
    for k in range(64):
        with torch.no_grad():
            x_t = norm(torch.from_numpy(seq[k:k + 1]))
            mu_t, h_t, _ = ac.step_one(x_t, h_t, None)
            ref = mu_t.clamp(-1.0, 1.0).numpy()[0]
        got = pol_np(seq[k])
        err = float(np.abs(ref - got).max())
        if err > max_err:
            max_err = err
    assert max_err < 1e-4, "v5 GRU NumPy parity failed: max_err=%.3e" % max_err
    return max_err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=float, default=2.6e8)
    ap.add_argument("--n-envs", type=int, default=8192)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--enc-dim", type=int, default=128)
    ap.add_argument("--gru-dim", type=int, default=128)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--ent", type=float, default=0.0022)
    ap.add_argument("--ent-final", type=float, default=0.0003)
    ap.add_argument("--pool", type=int, default=5500)
    ap.add_argument("--pool-seed", type=int, default=2030)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--n-eval-rd", type=int, default=240)
    ap.add_argument("--eval-every", type=float, default=8e7)
    ap.add_argument("--curr-frac", type=float, default=0.22)
    ap.add_argument("--lidar-p", type=float, default=0.82)
    ap.add_argument("--low-table-p", type=float, default=0.45)
    ap.add_argument("--shield-train-p", type=float, default=0.35)
    ap.add_argument("--clr-outer", type=float, default=0.58)
    ap.add_argument("--w-clr-outer", type=float, default=0.14)
    ap.add_argument("--w-close", type=float, default=0.35)
    ap.add_argument("--w-cbf", type=float, default=2.0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--resume-std", type=float, default=0.14)
    ap.add_argument("--compare-baseline", default="/content/rl_work/data/general_nav_policy.npz")
    ap.add_argument("--compare-v4", default="/content/rl_work/data/rd_v4_400m.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=105)
    ap.add_argument("--time-limit", type=float, default=1.05)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fc = RE.load_kakute_fc()
    gpu_name = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU"
    # Auto-scale n_envs up to 16384 if running on high-VRAM GPU (L4/A100/H100)
    if a.device.startswith("cuda") and a.n_envs == 8192:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram_gb >= 22.0:
            a.n_envs = 16384
    print("[rd_v5] Device=%s (%s) | n_envs=%d steps=%.0fM | GRU=%d | shield_p=%.2f low_tbl_p=%.2f w_cbf=%.2f" % (
        a.device, gpu_name, a.n_envs, a.steps / 1e6, a.gru_dim, a.shield_train_p, a.low_table_p, a.w_cbf), flush=True)

    t_pool = time.time()
    fam_w = [1.20, 1.0, 1.0, 1.90, 1.10, 1.35]
    pool = RE.rd_pool(a.pool, a.pool_seed, family_weights=fam_w)
    epool_gen = GL.general_pool(a.n_eval, 9999)
    epool_rd = RE.rd_pool(a.n_eval_rd, 20270)
    print("[rd_v5] Pools built in %.1fs (train=%d, eval_gen=%d, eval_rd=%d)" % (
        time.time() - t_pool, a.pool, a.n_eval, a.n_eval_rd), flush=True)

    t_geo = time.time()
    geo = RE.build_geodesic_fields_gpu(pool, device=a.device, grid_size=44, n_iters=110, batch_size=128)
    print("[rd_v5] Geodesic fields built on GPU in %.1fs (shape=%s)" % (
        time.time() - t_geo, tuple(geo["geo_dist"].shape)), flush=True)

    # Quick low-table 3D-vFOV A/B anchor for baseline & v4 on the exact same RDV5Env pool
    compare_low_tables = {}
    low_table_kw = dict(fc=fc, wind_hi=2.8, wind_p=0.5, est_bias_hi=0.50, est_bias_p=0.5,
                        drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.04,
                        vel_bias_sig=0.03, relock_jump_p=0.0, low_table_p=1.0)
    for cname, cpath in (("baseline_90m", a.compare_baseline), ("rd_v4_400m", a.compare_v4)):
        if cpath and os.path.isfile(cpath):
            cfn = EV.load_npz_policy(cpath, device=a.device)
            raw_f = lambda _n, _fn=cfn: _fn
            sh92_f = lambda _n, _fn=cfn: RE.make_exact_shielded_policy(_fn, hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80, repulse_speed=0.21)
            r_raw = eval_rd_gpu_fast(raw_f, epool_rd, 1.0, True, a.device, 24, low_table_kw, use_v5_env=True)
            r_sh = eval_rd_gpu_fast(sh92_f, epool_rd, 1.0, True, a.device, 24, low_table_kw, use_v5_env=True)
            compare_low_tables[cname] = {"raw": r_raw, "sh92": r_sh}
            print("[rd_v5] Anchor low_tables_vfov %-12s: raw=%.3f/%.3f sh92=%.3f/%.3f" % (
                cname, r_raw["success"], r_raw["crash"], r_sh["success"], r_sh["crash"]), flush=True)

    cfg = RV5.RDV5Cfg(
        n=a.n_envs,
        device=a.device,
        fc=fc,
        lidar_p=a.lidar_p,
        low_table_p=a.low_table_p,
        shield_train_p=a.shield_train_p,
        clr_outer=a.clr_outer,
        w_clr_outer=a.w_clr_outer,
        w_close=a.w_close,
        w_cbf=a.w_cbf,
        use_geodesic=True,
    )
    env = RV5.RDV5Env(pool, cfg, seed=a.seed, geo_fields=geo)
    ppo = RecurrentAsymPPO(
        env, enc_dim=a.enc_dim, gru_dim=a.gru_dim, head_dim=a.head_dim,
        lr=a.lr, horizon=a.horizon, epochs=a.epochs, minibatches=a.minibatches,
        ent_coef=a.ent, ent_final=a.ent_final, device=a.device,
    )
    resumed = False
    if a.resume and os.path.isfile(a.resume):
        ppo.load(torch.load(a.resume, map_location=a.device))
        resumed = True
        if a.resume_std > 0:
            with torch.no_grad():
                ppo.ac.log_std.clamp_(min=math.log(a.resume_std))
        print("[rd_v5] Resumed from %s at %.2fM steps" % (a.resume, ppo.steps / 1e6), flush=True)
    start_steps = ppo.steps

    # Instant t=0 pre-flight check of state/export/load/64-step GRU NumPy parity (<0.1s)
    _ck0 = ppo.state()
    _tmp_npz = os.path.join(a.out, "_preflight_v5.npz")
    export_v5_npz(_ck0, _tmp_npz, meta="preflight")
    _err0 = verify_v5_numpy_parity(_ck0, _tmp_npz)
    os.remove(_tmp_npz)
    print("[rd_v5] Pre-flight save/export/64-step GRU NumPy parity OK (max_err=%.2e)" % _err0, flush=True)

    best_score = -1e9
    best_ck = None
    best_tag = "init"
    eval_history = []

    def maybe_best(r, tag):
        nonlocal best_score, best_ck, best_tag
        sc = composite_score(r)
        eval_history.append({
            "tag": tag, "steps": int(ppo.steps), "score": round(sc, 4),
            "v1": [r["v1_lidar"]["success"], r["v1_lidar"]["crash"], r["v1_lidar"]["minclr_p10_success"]],
            "drift": [r["v1_drift"]["success"], r["v1_drift"]["crash"]],
            "rth": [r["v07_rth"]["success"], r["v07_rth"]["crash"]],
            "depth": [r["v1_depth"]["success"], r["v1_depth"]["crash"]],
            "sh92": [r["v1_lidar_sh92"]["success"], r["v1_lidar_sh92"]["crash"]],
            "byst": [r["rd_bystanders"]["success"], r["rd_bystanders"]["crash"]],
            "black": [r["rd_blackouts"]["success"], r["rd_blackouts"]["crash"]],
            "ext": [r["rd_extreme"]["success"], r["rd_extreme"]["crash"]],
            "low_tbl": [r["rd_low_tables_vfov"]["success"], r["rd_low_tables_vfov"]["crash"]],
            "low_tbl_sh92": [r["rd_low_tables_vfov_sh92"]["success"], r["rd_low_tables_vfov_sh92"]["crash"]],
            "corr_bend": r["v1_lidar"]["by_family"]["corridor_bend"]["success"],
        })
        if sc >= best_score:
            best_score = sc
            best_ck = ppo.state()
            best_tag = tag
            torch.save(best_ck, os.path.join(a.out, "best_ckpt.pt"))
            export_v5_npz(
                best_ck,
                os.path.join(a.out, "rd_v5_gru_policy.npz"),
                meta="rd_v5_gru128_asym_cbf best(%s,sc=%.3f,v1=%.2f/%.2f,sh92=%.2f/%.2f,lt=%.2f/%.2f) %.0fM" % (
                    tag, sc, r["v1_lidar"]["success"], r["v1_lidar"]["crash"],
                    r["v1_lidar_sh92"]["success"], r["v1_lidar_sh92"]["crash"],
                    r["rd_low_tables_vfov"]["success"], r["rd_low_tables_vfov"]["crash"],
                    ppo.steps / 1e6,
                ),
            )
        return sc

    fcsv = open(os.path.join(a.out, "curves.csv"), "w")
    w = csv.DictWriter(fcsv, ["steps", "wall_s", "sps", "ret", "success", "crash", "lost", "timeout",
                              "minclr", "ep_len", "n_ep", "level", "difficulty", "pi_loss", "v_loss",
                              "kl", "clipfrac", "std", "lr"])
    w.writeheader()

    next_eval = (ppo.steps + a.eval_every) if a.eval_every > 0 else float("inf")
    t_train = time.time()
    it = 0
    while ppo.steps < a.steps:
        frac = (ppo.steps - start_steps) / max(1.0, a.steps - start_steps)
        if resumed:
            env.c.max_level = 4
            env.c.difficulty = 1.0
        else:
            cf = min(1.0, frac / max(0.05, a.curr_frac))
            env.c.max_level = min(4, int(5 * cf))
            env.c.difficulty = 0.25 + 0.75 * cf
        t_it = time.time()
        st = ppo.update(frac)
        dt_it = max(1e-3, time.time() - t_it)
        ep = ppo.last_ep
        row = {
            "steps": ppo.steps,
            "wall_s": round(time.time() - t_train, 1),
            "sps": round(env.N * ppo.h_len / dt_it),
            "ret": round(ppo.last_ret, 4),
            "success": round(ep["success"], 4) if ep["success"] != "" else "",
            "crash": round(ep["crash"], 4) if ep["crash"] != "" else "",
            "lost": round(ep["lost"], 4) if ep["lost"] != "" else "",
            "timeout": round(ep["timeout"], 4) if ep["timeout"] != "" else "",
            "minclr": round(ep["minclr"], 4) if ep["minclr"] != "" else "",
            "ep_len": round(ep["ep_len"], 1) if ep["ep_len"] != "" else "",
            "n_ep": ep["n_ep"],
            "level": env.c.max_level,
            "difficulty": round(env.c.difficulty, 3),
        }
        row.update({k: round(v, 5) for k, v in st.items()})
        w.writerow(row)
        fcsv.flush()

        if it % 10 == 0:
            fmt = lambda x: ("%.2f" % x) if x != "" else " -  "
            print("%7.2fM  %6.0f sps  succ %s crash %s to %s clr %s  lvl %d diff %.2f  std %.2f kl %.4f" % (
                ppo.steps / 1e6, row["sps"], fmt(row["success"]), fmt(row["crash"]), fmt(row["timeout"]),
                fmt(row["minclr"]), env.c.max_level, env.c.difficulty, st["std"], st["kl"]), flush=True)

        if ppo.steps >= next_eval:
            tag = "%dM" % round(ppo.steps / 1e6)
            t_ev = time.time()
            r = eval_policy_full(ppo.policy_factory(), epool_gen, epool_rd, fc, a.device, full_shield_sweep=False)
            sc = maybe_best(r, tag)
            print("[eval %s in %.1fs] sc=%.4f (best=%.4f @ %s) | v1=%.3f/%.3f sh92=%.3f/%.3f depth=%.2f/%.2f "
                  "corr=%.2f byst=%.3f/%.3f black=%.3f/%.3f ext=%.3f/%.3f lowtbl=%.3f/%.3f" % (
                      tag, time.time() - t_ev, sc, best_score, best_tag,
                      r["v1_lidar"]["success"], r["v1_lidar"]["crash"],
                      r["v1_lidar_sh92"]["success"], r["v1_lidar_sh92"]["crash"],
                      r["v1_depth"]["success"], r["v1_depth"]["crash"],
                      r["v1_lidar"]["by_family"]["corridor_bend"]["success"],
                      r["rd_bystanders"]["success"], r["rd_bystanders"]["crash"],
                      r["rd_blackouts"]["success"], r["rd_blackouts"]["crash"],
                      r["rd_extreme"]["success"], r["rd_extreme"]["crash"],
                      r["rd_low_tables_vfov"]["success"], r["rd_low_tables_vfov"]["crash"]), flush=True)
            next_eval += a.eval_every

        it += 1
        if a.time_limit > 0 and (time.time() - t0) > a.time_limit * 3600.0:
            print("[rd_v5] Reached wall time limit %.2f h at %.2fM steps" % (a.time_limit, ppo.steps / 1e6), flush=True)
            break
    fcsv.close()

    t_fin = time.time()
    r_fin = eval_policy_full(ppo.policy_factory(), epool_gen, epool_rd, fc, a.device, full_shield_sweep=True)
    maybe_best(r_fin, "final")
    if best_ck is not None and best_tag != "final":
        ppo.load(best_ck)
        r_best = eval_policy_full(ppo.policy_factory(), epool_gen, epool_rd, fc, a.device, full_shield_sweep=True)
    else:
        r_best = r_fin

    npz_path = os.path.join(a.out, "rd_v5_gru_policy.npz")
    parity_err = verify_v5_numpy_parity(best_ck, npz_path)
    print("[rd_v5] Final eval %.1fs | Exported %s | 64-step GRU NumPy parity max_err=%.2e" % (
        time.time() - t_fin, npz_path, parity_err), flush=True)

    summary = {
        "date": "2026-12-17",
        "arch": "gru_v5 (81->128->GRU128->skip256->128->2, Asymmetric Critic 237->256->256->1)",
        "device": "%s (%s)" % (a.device, gpu_name),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "total_steps": int(ppo.steps),
        "best_tag": best_tag,
        "best_steps": int(best_ck["steps"]) if best_ck else int(ppo.steps),
        "best_score": round(best_score, 4),
        "numpy_parity_64step_max_err": parity_err,
        "fc": fc,
        "compare_low_tables_vfov": compare_low_tables,
        "eval_history": eval_history,
        "best_eval": r_best,
    }
    with open(os.path.join(a.out, "rd_v5_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print("[rd_v5] DONE in %.2f min | best_score=%.4f | low_tbl=%.3f/%.3f | byst=%.3f/%.3f | depth=%.3f/%.3f" % (
        summary["wall_min"], best_score,
        r_best["rd_low_tables_vfov"]["success"], r_best["rd_low_tables_vfov"]["crash"],
        r_best["rd_bystanders"]["success"], r_best["rd_bystanders"]["crash"],
        r_best["v1_depth"]["success"], r_best["v1_depth"]["crash"]), flush=True)


if __name__ == "__main__":
    main()
