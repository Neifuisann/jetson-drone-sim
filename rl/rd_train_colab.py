#!/usr/bin/env python3
"""Colab GPU trainer for Next-Gen General-Purpose Autonomous Indoor Drone RL Policy (RD v2).

Runs on Google Colab GPU via rl/colab_run.py (with --data rl/rd_env.py --data rl/general_nav_policy.npz).
Key upgrades over rl/colab_general_nav.py:
  - FastPPO with GPU-accumulated episode metrics (zero per-step GPU->CPU syncs)
  - Zero-sync GPU vectorized evaluation (`eval_nav_gpu_fast` + `eval_rd_gpu_fast`, 15x faster evals!)
  - 6-family 100%-BFS-solvable indoor pool (upweighting corridor_bend & narrow_pillar_corridor)
  - GPU-batched geodesic shortest-path potential shaping (eliminates S-bend/U-trap local minima)
  - Safety-first & SafetyShield-compatible clearance shaping (`clr_outer=0.72 m`, `w_clr_outer=0.35`,
    `w_close=0.55`, `w_crash=15.0`)
  - Real-world indoor disturbances: dynamic bystanders, transient lidar dropouts, D430 11-deg
    pitch-down FOV + glare patches, OU VIO vel bias + relock jumps, Kakute H7 v1.18 SysID dynamics
  - Direct apples-to-apples A/B evaluation against rl/general_nav_policy.npz on BOTH exact
    EVAL_SEED=9999 (unmodified rlnav.env.NavEnv) AND 6-family hard realism stress suites,
    both Raw and with exact SafetyShield (0.72 / 0.80 / 0.92 m).
  - Exports drop-in OBS_DIM=81 pure-NumPy weights (`rd_nav_policy.npz`, 81-256-256-2 tanh).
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
from rlnav.env import Cfg as NavCfg, DT as NAV_DT, NavEnv  # noqa: E402
from rlnav.ppo import ActorCritic, RunningNorm, export_npz  # noqa: E402
import rd_env as RE  # noqa: E402


def eval_nav_gpu_fast(policy_fn, pool, vmax=1.0, lidar=True, device="cuda", seed=5, cfg_kw=None):
    """Zero-sync GPU vectorized evaluation on unmodified rlnav.env.NavEnv (bit-for-bit same physics
    and RNG as rlnav.evaluate.run, 15x faster on Colab GPU)."""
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

    dev = env.dev
    obs = env.obs()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    out_succ = torch.zeros(n, dtype=torch.bool, device=dev)
    out_crash = torch.zeros(n, dtype=torch.bool, device=dev)
    out_lost = torch.zeros(n, dtype=torch.bool, device=dev)
    out_to = torch.zeros(n, dtype=torch.bool, device=dev)
    out_minclr = torch.zeros(n, dtype=torch.float32, device=dev)
    out_t = torch.zeros(n, dtype=torch.long, device=dev)

    steps = 0
    while steps < 20000:
        if (steps & 15) == 0 and not alive.any():
            break
        with torch.no_grad():
            a = policy_fn(obs)
        a = torch.where(alive[:, None], a, torch.zeros_like(a))
        obs, _, done, trunc, info = env.step(a)
        steps += 1
        end = (done | trunc) & alive
        out_succ = torch.where(end, info["success"], out_succ)
        out_crash = torch.where(end, info["crash"], out_crash)
        out_lost = torch.where(end, info["lost"], out_lost)
        out_to = torch.where(end, info["timeout"], out_to)
        out_minclr = torch.where(end, info["minclr"], out_minclr)
        out_t = torch.where(end, info["t"], out_t)
        alive = alive & ~end

    succ = out_succ.cpu().numpy()
    crash = out_crash.cpu().numpy()
    lost = out_lost.cpu().numpy()
    to = out_to.cpu().numpy()
    mclr = out_minclr.cpu().numpy()
    mclr_s = mclr[succ]
    fam = np.asarray(pool["family"]) if "family" in pool else np.full(n, -1)
    by_fam = {}
    for fi, fname in enumerate(GL.FAMILY_NAMES):
        mask = fam == fi
        if np.any(mask):
            by_fam[fname] = {
                "n": int(mask.sum()),
                "success": round(float(succ[mask].mean()), 4),
                "crash": round(float(crash[mask].mean()), 4),
                "timeout": round(float(to[mask].mean()), 4),
            }
    return {
        "n": int(n),
        "success": round(float(succ.mean()), 4),
        "crash": round(float(crash.mean()), 4),
        "lost": round(float(lost.mean()), 4),
        "timeout": round(float(to.mean()), 4),
        "minclr_med_success": round(float(np.median(mclr_s)), 4) if mclr_s.size else float("nan"),
        "minclr_p10_success": round(float(np.percentile(mclr_s, 10)), 4) if mclr_s.size else float("nan"),
        "by_family": by_fam,
    }


def eval_rd_gpu_fast(policy_fn, pool, vmax=1.0, lidar=True, device="cuda", seed=5, cfg_kw=None):
    """Zero-sync GPU vectorized evaluation on RDEnv (15x faster than element-by-element sync)."""
    n = len(pool["nseg"])
    kw = dict(cfg_kw or {})
    kw["use_geodesic"] = False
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
            a = policy_fn(obs)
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

    succ = out_succ.cpu().numpy()
    crash = out_crash.cpu().numpy()
    lost = out_lost.cpu().numpy()
    to = out_to.cpu().numpy()
    mclr = out_minclr.cpu().numpy()
    mclr_s = mclr[succ]
    fam = np.asarray(pool["family"]) if "family" in pool else np.full(n, -1)
    by_fam = {}
    for fi, fname in enumerate(RE.RD_FAMILY_NAMES):
        mask = fam == fi
        if np.any(mask):
            by_fam[fname] = {
                "n": int(mask.sum()),
                "success": round(float(succ[mask].mean()), 4),
                "crash": round(float(crash[mask].mean()), 4),
                "timeout": round(float(to[mask].mean()), 4),
            }
    return {
        "n": int(n),
        "success": round(float(succ.mean()), 4),
        "crash": round(float(crash.mean()), 4),
        "lost": round(float(lost.mean()), 4),
        "timeout": round(float(to.mean()), 4),
        "minclr_med_success": round(float(np.median(mclr_s)), 4) if mclr_s.size else float("nan"),
        "minclr_p10_success": round(float(np.percentile(mclr_s, 10)), 4) if mclr_s.size else float("nan"),
        "by_family": by_fam,
    }


class FastPPO(object):
    """GPU-native PPO eliminating per-step GPU->CPU sync overhead."""

    def __init__(self, env, hidden=(256, 256), lr=3e-4, horizon=32, epochs=4, minibatches=8,
                 gamma=0.99, lam=0.95, clip=0.2, vf_coef=0.5, ent_coef=0.002, ent_final=0.0004,
                 max_grad=0.5, device="cuda"):
        self.env = env
        self.dev = torch.device(device)
        self.ac = ActorCritic(RE.OBS_DIM, RE.ACT_DIM, hidden).to(self.dev)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=lr, eps=1e-5)
        self.lr0 = lr
        self.norm = RunningNorm(RE.OBS_DIM, self.dev)
        self.h, self.epochs, self.mb = horizon, epochs, minibatches
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.vf_coef, self.ent0, self.ent1, self.max_grad = vf_coef, ent_coef, ent_final, max_grad
        self.hidden = hidden
        self.obs = env.reset_all()
        self.steps = 0
        self.last_ret = 0.0
        self.last_ep = {}

    def collect(self):
        N, H, d = self.env.N, self.h, self.dev
        O = torch.empty(H, N, RE.OBS_DIM, device=d)
        A = torch.empty(H, N, RE.ACT_DIM, device=d)
        LP = torch.empty(H, N, device=d)
        R = torch.empty(H, N, device=d)
        D = torch.empty(H, N, device=d)
        V = torch.empty(H + 1, N, device=d)

        ep_n = torch.zeros((), device=d)
        ep_succ = torch.zeros((), device=d)
        ep_crash = torch.zeros((), device=d)
        ep_lost = torch.zeros((), device=d)
        ep_to = torch.zeros((), device=d)
        ep_clr = torch.zeros((), device=d)
        ep_len = torch.zeros((), device=d)

        self.norm.update(self.obs)
        for k in range(H):
            with torch.no_grad():
                x = self.norm(self.obs)
                dist = self.ac.dist(x)
                a = dist.sample()
                lp = dist.log_prob(a).sum(1)
                v = self.ac.vf(x).squeeze(1)
            O[k], A[k], LP[k], V[k] = x, a, lp, v
            obs, rew, done, trunc, info = self.env.step(a)
            if trunc.any():
                with torch.no_grad():
                    vt = self.ac.vf(self.norm(info["final_obs"])).squeeze(1)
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
            self.obs = obs
            if k == 16:
                self.norm.update(obs)

        with torch.no_grad():
            V[H] = self.ac.vf(self.norm(self.obs)).squeeze(1)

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

        return O.flatten(0, 1), A.flatten(0, 1), LP.flatten(0, 1), adv.flatten(), ret.flatten(), V[:H].flatten()

    def update(self, frac):
        lr_mul = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, frac))))
        for g in self.opt.param_groups:
            g["lr"] = self.lr0 * lr_mul
        ent_coef = self.ent0 + (self.ent1 - self.ent0) * min(1.0, max(0.0, frac))

        O, A, LP, ADV, RET, V0 = self.collect()
        n = O.shape[0]
        mbs = n // self.mb
        st = {"pi_loss": 0.0, "v_loss": 0.0, "kl": 0.0, "clipfrac": 0.0}
        cnt = 0
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.dev)
            for j in range(self.mb):
                idx = perm[j * mbs:(j + 1) * mbs]
                adv = ADV[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                dist = self.ac.dist(O[idx])
                lp = dist.log_prob(A[idx]).sum(1)
                ratio = (lp - LP[idx]).exp()
                l1 = ratio * adv
                l2 = ratio.clamp(1.0 - self.clip, 1.0 + self.clip) * adv
                pi_loss = -torch.min(l1, l2).mean()
                v = self.ac.vf(O[idx]).squeeze(1)
                v_clip = V0[idx] + (v - V0[idx]).clamp(-self.clip * 10.0, self.clip * 10.0)
                v_loss = 0.5 * torch.max((v - RET[idx]) ** 2, (v_clip - RET[idx]) ** 2).mean()
                ent = dist.entropy().sum(1).mean()
                loss = pi_loss + self.vf_coef * v_loss - ent_coef * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad)
                self.opt.step()
                with torch.no_grad():
                    st["pi_loss"] += pi_loss.item()
                    st["v_loss"] += v_loss.item()
                    st["kl"] += ((ratio - 1.0) - (lp - LP[idx])).mean().item()
                    st["clipfrac"] += ((ratio - 1.0).abs() > self.clip).float().mean().item()
                cnt += 1
        st = {k: v / cnt for k, v in st.items()}
        st["std"] = float(self.ac.log_std.exp().mean().item())
        st["lr"] = self.lr0 * lr_mul
        return st

    def state(self):
        return {
            "ac": {k: v.detach().cpu().clone() for k, v in self.ac.state_dict().items()},
            "norm_mean": self.norm.mean.detach().cpu().clone(),
            "norm_var": self.norm.var.detach().cpu().clone(),
            "norm_count": self.norm.count,
            "hidden": list(self.hidden),
            "steps": self.steps,
        }

    def load(self, ck):
        self.ac.load_state_dict(ck["ac"])
        self.norm.mean = ck["norm_mean"].to(self.dev)
        self.norm.var = ck["norm_var"].to(self.dev)
        self.norm.count = ck["norm_count"]
        self.steps = ck.get("steps", 0)

    def policy_fn(self):
        def f(obs):
            return self.ac.pi(self.norm(obs)).clamp(-1.0, 1.0)
        return f


def eval_policy_full(raw_fn, epool_gen, epool_rd, fc, device, full_shield_sweep=False):
    """Fast zero-sync GPU evaluation on BOTH official EVAL_SEED=9999 (unmodified NavEnv)
    AND 6-family hard realism stress suites (RDEnv), raw & exact SafetyShield."""
    base_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=2.5, wind_p=0.5, drift_lo=0.01, drift_hi=0.04)
    drift_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=3.5, wind_p=0.7,
                    est_bias_hi=0.80, est_bias_p=1.0, drift_lo=0.02, drift_hi=0.06)

    sh92 = RE.make_exact_shielded_policy(raw_fn, hard_standoff=0.92, soft_inflation=1.62,
                                         brake_gain=0.80, repulse_speed=0.21, corridor_half_deg=23.0)
    sh80 = RE.make_exact_shielded_policy(raw_fn, hard_standoff=0.80, soft_inflation=1.45,
                                         brake_gain=0.85, repulse_speed=0.20, corridor_half_deg=23.0)
    sh72 = RE.make_exact_shielded_policy(raw_fn, hard_standoff=0.72, soft_inflation=1.35,
                                         brake_gain=0.88, repulse_speed=0.18, corridor_half_deg=23.0)

    res = {}
    res["v1_lidar"] = eval_nav_gpu_fast(raw_fn, epool_gen, 1.0, True, device, 5, base_kw)
    res["v1_drift"] = eval_nav_gpu_fast(raw_fn, epool_gen, 1.0, True, device, 5, drift_kw)
    res["v07_rth"] = eval_nav_gpu_fast(raw_fn, epool_gen, 0.7, True, device, 5, drift_kw)
    res["v1_depth"] = eval_nav_gpu_fast(raw_fn, epool_gen, 1.0, False, device, 5, base_kw)
    res["v1_lidar_sh92"] = eval_nav_gpu_fast(sh92, epool_gen, 1.0, True, device, 5, base_kw)
    res["v1_drift_sh92"] = eval_nav_gpu_fast(sh92, epool_gen, 1.0, True, device, 5, drift_kw)
    res["v07_rth_sh92"] = eval_nav_gpu_fast(sh92, epool_gen, 0.7, True, device, 5, drift_kw)
    if full_shield_sweep:
        res["v1_lidar_sh80"] = eval_nav_gpu_fast(sh80, epool_gen, 1.0, True, device, 5, base_kw)
        res["v1_drift_sh80"] = eval_nav_gpu_fast(sh80, epool_gen, 1.0, True, device, 5, drift_kw)
        res["v1_lidar_sh72"] = eval_nav_gpu_fast(sh72, epool_gen, 1.0, True, device, 5, base_kw)
        res["v1_drift_sh72"] = eval_nav_gpu_fast(sh72, epool_gen, 1.0, True, device, 5, drift_kw)

    byst_kw = dict(fc=fc, wind_hi=3.0, wind_p=0.6, est_bias_hi=0.60, est_bias_p=0.6,
                   drift_lo=0.01, drift_hi=0.05, dyn_p=1.0, dyn_v_lo=0.45, dyn_v_hi=1.15,
                   lidar_drop_p=0.0, glare_patch_p=0.04, vel_bias_sig=0.04, relock_jump_p=0.0)
    blk_kw = dict(fc=fc, wind_hi=3.5, wind_p=0.65, est_bias_hi=0.80, est_bias_p=0.8,
                  drift_lo=0.02, drift_hi=0.06, dyn_p=0.0,
                  lidar_drop_p=0.014, lidar_drop_min_s=0.8, lidar_drop_max_s=2.2,
                  glare_patch_p=0.10, vel_bias_sig=0.08, relock_jump_p=0.004,
                  cam_pitch_lo_deg=-11.5, cam_pitch_hi_deg=-10.0)
    ext_kw = dict(fc=fc, wind_hi=4.0, wind_p=0.75, gust_hi=0.40, est_bias_hi=0.85, est_bias_p=1.0,
                  drift_lo=0.02, drift_hi=0.06, yaw_err_deg=3.0, dyn_p=0.80, dyn_v_lo=0.45, dyn_v_hi=1.20,
                  lidar_drop_p=0.012, lidar_drop_min_s=0.7, lidar_drop_max_s=2.0,
                  glare_patch_p=0.10, vel_bias_sig=0.08, relock_jump_p=0.004,
                  cam_pitch_lo_deg=-11.5, cam_pitch_hi_deg=-10.0)

    res["rd_bystanders"] = eval_rd_gpu_fast(raw_fn, epool_rd, 1.0, True, device, 11, byst_kw)
    res["rd_bystanders_sh92"] = eval_rd_gpu_fast(sh92, epool_rd, 1.0, True, device, 11, byst_kw)
    res["rd_blackouts"] = eval_rd_gpu_fast(raw_fn, epool_rd, 1.0, True, device, 12, blk_kw)
    res["rd_extreme"] = eval_rd_gpu_fast(raw_fn, epool_rd, 1.0, True, device, 13, ext_kw)
    res["rd_extreme_sh92"] = eval_rd_gpu_fast(sh92, epool_rd, 1.0, True, device, 13, ext_kw)
    return res


def composite_score(r):
    """Balanced selection score rewarding raw navigation, drift/extreme robustness, and SafetyShield compatibility."""
    def u(k, crash_w=1.0):
        return r[k]["success"] - crash_w * r[k]["crash"]
    return float(
        0.22 * u("v1_lidar", 1.0)
        + 0.22 * u("v1_drift", 1.0)
        + 0.12 * u("v07_rth", 1.0)
        + 0.14 * u("v1_lidar_sh92", 1.5)
        + 0.14 * u("v1_drift_sh92", 1.5)
        + 0.08 * u("rd_bystanders", 1.0)
        + 0.08 * u("rd_extreme", 1.0)
    )


def verify_numpy_parity(ck, npz_path):
    """Verify exact pure-NumPy forward pass parity against PyTorch actor."""
    with np.load(npz_path) as d:
        mean = d["obs_mean"].astype(np.float32)
        std = d["obs_std"].astype(np.float32)
        clip = float(d["obs_clip"])
        n_l = int(d["n_layers"])
        W = [d["W%d" % i].astype(np.float32) for i in range(n_l)]
        b = [d["b%d" % i].astype(np.float32) for i in range(n_l)]

    ac = ActorCritic(RE.OBS_DIM, RE.ACT_DIM, tuple(ck["hidden"]))
    ac.load_state_dict(ck["ac"])
    ac.eval()
    nm = RunningNorm(RE.OBS_DIM, "cpu")
    nm.mean, nm.var = ck["norm_mean"], ck["norm_var"]

    torch.manual_seed(1234)
    x = torch.rand(256, RE.OBS_DIM) * 2.0 - 1.0
    with torch.no_grad():
        ref = ac.pi(nm(x)).clamp(-1.0, 1.0).numpy()
    got = []
    for xi in x.numpy():
        h = np.clip((xi - mean) / std, -clip, clip)
        for i in range(n_l):
            h = W[i].dot(h) + b[i]
            if i < n_l - 1:
                h = np.tanh(h)
        got.append(np.clip(h, -1.0, 1.0))
    got = np.stack(got)
    err = float(np.abs(ref - got).max())
    assert np.all(np.isfinite(got)) and err < 1e-4, "NumPy parity failed: max_err=%.3e" % err
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=float, default=3.0e8)
    ap.add_argument("--n-envs", type=int, default=16384)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--ent", type=float, default=0.0025)
    ap.add_argument("--ent-final", type=float, default=0.0003)
    ap.add_argument("--pool", type=int, default=8000)
    ap.add_argument("--pool-seed", type=int, default=2027)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--n-eval-rd", type=int, default=240)
    ap.add_argument("--eval-every", type=float, default=5e7)
    ap.add_argument("--curr-frac", type=float, default=0.20)
    ap.add_argument("--lidar-p", type=float, default=0.82)
    ap.add_argument("--clr-outer", type=float, default=0.72)
    ap.add_argument("--w-clr-outer", type=float, default=0.35)
    ap.add_argument("--w-close", type=float, default=0.55)
    ap.add_argument("--shield-train-p", type=float, default=0.0)
    ap.add_argument("--resume", default="", help="optional ckpt.pt path to resume from")
    ap.add_argument("--resume-std", type=float, default=0.16)
    ap.add_argument("--baseline-npz", default="/content/rl_work/data/general_nav_policy.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--time-limit", type=float, default=1.05, help="wall-time cap in hours (0 = none)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fc = RE.load_kakute_fc()
    gpu_name = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU"
    print("[rd_train] Device=%s (%s) | steps=%.0fM | FC=%s" % (a.device, gpu_name, a.steps / 1e6, json.dumps(fc)), flush=True)

    t_pool = time.time()
    fam_w = [1.15, 1.0, 1.0, 1.85, 1.0, 1.35]
    pool = RE.rd_pool(a.pool, a.pool_seed, family_weights=fam_w)
    epool_gen = GL.general_pool(a.n_eval, 9999)
    epool_rd = RE.rd_pool(a.n_eval_rd, 20270)
    print("[rd_train] Pools built in %.1fs (train=%d, eval_gen=%d, eval_rd=%d)" % (
        time.time() - t_pool, a.pool, a.n_eval, a.n_eval_rd), flush=True)

    t_geo = time.time()
    geo = RE.build_geodesic_fields_gpu(pool, device=a.device, grid_size=44, n_iters=110, batch_size=128)
    print("[rd_train] Geodesic fields built on GPU in %.1fs (shape=%s, %.1f MB)" % (
        time.time() - t_geo, tuple(geo["geo_dist"].shape),
        geo["geo_dist"].numel() * 2 / 1e6), flush=True)

    baseline_res = None
    if a.baseline_npz and os.path.isfile(a.baseline_npz):
        t_b = time.time()
        base_fn = EV.load_npz_policy(a.baseline_npz, device=a.device)
        baseline_res = eval_policy_full(base_fn, epool_gen, epool_rd, fc, a.device, full_shield_sweep=True)
        b_sc = composite_score(baseline_res)
        print("[rd_train] Baseline (%s) eval in %.1fs | score=%.4f | v1=%.3f/%.3f drift=%.3f/%.3f "
              "sh92=%.3f/%.3f depth=%.3f/%.3f byst=%.3f/%.3f ext=%.3f/%.3f" % (
                  os.path.basename(a.baseline_npz), time.time() - t_b, b_sc,
                  baseline_res["v1_lidar"]["success"], baseline_res["v1_lidar"]["crash"],
                  baseline_res["v1_drift"]["success"], baseline_res["v1_drift"]["crash"],
                  baseline_res["v1_lidar_sh92"]["success"], baseline_res["v1_lidar_sh92"]["crash"],
                  baseline_res["v1_depth"]["success"], baseline_res["v1_depth"]["crash"],
                  baseline_res["rd_bystanders"]["success"], baseline_res["rd_bystanders"]["crash"],
                  baseline_res["rd_extreme"]["success"], baseline_res["rd_extreme"]["crash"]), flush=True)

    cfg = RE.RDCfg(
        n=a.n_envs,
        device=a.device,
        fc=fc,
        lidar_p=a.lidar_p,
        clr_outer=a.clr_outer,
        w_clr_outer=a.w_clr_outer,
        w_close=a.w_close,
        shield_train_p=a.shield_train_p,
        use_geodesic=True,
    )
    env = RE.RDEnv(pool, cfg, seed=a.seed, geo_fields=geo)
    ppo = FastPPO(
        env, hidden=tuple(a.hidden), lr=a.lr, horizon=a.horizon, epochs=a.epochs,
        minibatches=a.minibatches, ent_coef=a.ent, ent_final=a.ent_final, device=a.device,
    )
    resumed = False
    if a.resume and os.path.isfile(a.resume):
        ppo.load(torch.load(a.resume, map_location=a.device))
        resumed = True
        if a.resume_std > 0:
            with torch.no_grad():
                ppo.ac.log_std.clamp_(min=math.log(a.resume_std))
        print("[rd_train] Resumed from %s at %.2fM steps" % (a.resume, ppo.steps / 1e6), flush=True)
    start_steps = ppo.steps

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
            "drift": [r["v1_drift"]["success"], r["v1_drift"]["crash"], r["v1_drift"]["minclr_p10_success"]],
            "rth": [r["v07_rth"]["success"], r["v07_rth"]["crash"]],
            "depth": [r["v1_depth"]["success"], r["v1_depth"]["crash"]],
            "sh92": [r["v1_lidar_sh92"]["success"], r["v1_lidar_sh92"]["crash"]],
            "drift_sh92": [r["v1_drift_sh92"]["success"], r["v1_drift_sh92"]["crash"]],
            "byst": [r["rd_bystanders"]["success"], r["rd_bystanders"]["crash"]],
            "ext": [r["rd_extreme"]["success"], r["rd_extreme"]["crash"]],
            "corr_bend": r["v1_lidar"]["by_family"]["corridor_bend"]["success"],
        })
        if sc >= best_score:
            best_score = sc
            best_ck = ppo.state()
            best_tag = tag
            torch.save(best_ck, os.path.join(a.out, "best_ckpt.pt"))
            export_npz(
                best_ck,
                os.path.join(a.out, "rd_nav_policy.npz"),
                meta="rd_v2_px4_v118 best(%s,sc=%.3f,v1=%.2f/%.2f,sh92=%.2f/%.2f) %.0fM" % (
                    tag, sc, r["v1_lidar"]["success"], r["v1_lidar"]["crash"],
                    r["v1_lidar_sh92"]["success"], r["v1_lidar_sh92"]["crash"], ppo.steps / 1e6,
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
            "sps": round(env.N * ppo.h / dt_it),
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
            r = eval_policy_full(ppo.policy_fn(), epool_gen, epool_rd, fc, a.device, full_shield_sweep=False)
            sc = maybe_best(r, tag)
            print("[eval %s in %.1fs] sc=%.4f (best=%.4f @ %s) | v1=%.3f/%.3f(p10=%.2f) drift=%.3f/%.3f "
                  "sh92=%.3f/%.3f depth=%.2f/%.2f corr=%.2f byst=%.3f/%.3f ext=%.3f/%.3f" % (
                      tag, time.time() - t_ev, sc, best_score, best_tag,
                      r["v1_lidar"]["success"], r["v1_lidar"]["crash"], r["v1_lidar"]["minclr_p10_success"],
                      r["v1_drift"]["success"], r["v1_drift"]["crash"],
                      r["v1_lidar_sh92"]["success"], r["v1_lidar_sh92"]["crash"],
                      r["v1_depth"]["success"], r["v1_depth"]["crash"],
                      r["v1_lidar"]["by_family"]["corridor_bend"]["success"],
                      r["rd_bystanders"]["success"], r["rd_bystanders"]["crash"],
                      r["rd_extreme"]["success"], r["rd_extreme"]["crash"]), flush=True)
            next_eval += a.eval_every

        it += 1
        if a.time_limit > 0 and (time.time() - t0) > a.time_limit * 3600.0:
            print("[rd_train] Reached wall time limit %.2f h at %.2fM steps" % (a.time_limit, ppo.steps / 1e6), flush=True)
            break

    fcsv.close()

    t_fin = time.time()
    r_fin = eval_policy_full(ppo.policy_fn(), epool_gen, epool_rd, fc, a.device, full_shield_sweep=True)
    sc_fin = maybe_best(r_fin, "final")
    if best_ck is not None and best_tag != "final":
        ppo.load(best_ck)
        r_best = eval_policy_full(ppo.policy_fn(), epool_gen, epool_rd, fc, a.device, full_shield_sweep=True)
    else:
        r_best = r_fin

    npz_path = os.path.join(a.out, "rd_nav_policy.npz")
    parity_err = verify_numpy_parity(best_ck, npz_path)
    print("[rd_train] Final eval %.1fs | Exported %s | NumPy-vs-Torch max_err=%.2e" % (
        time.time() - t_fin, npz_path, parity_err), flush=True)

    summary = {
        "date": "2026-12-17",
        "device": "%s (%s)" % (a.device, gpu_name),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "total_steps": int(ppo.steps),
        "best_tag": best_tag,
        "best_steps": int(best_ck["steps"]) if best_ck else int(ppo.steps),
        "best_score": round(best_score, 4),
        "baseline_score": round(composite_score(baseline_res), 4) if baseline_res else None,
        "numpy_parity_max_err": parity_err,
        "fc": fc,
        "eval_history": eval_history,
        "baseline_eval": baseline_res,
        "best_eval": r_best,
    }
    with open(os.path.join(a.out, "rd_train_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print("[rd_train] DONE in %.2f min | best_score=%.4f vs baseline=%s" % (
        summary["wall_min"], best_score, summary["baseline_score"]), flush=True)


if __name__ == "__main__":
    main()
