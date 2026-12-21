#!/usr/bin/env python3
"""Next-Gen v6 Colab GPU Trainer: Recurrent GRU-128 + Exact CBF-QP Shield-in-the-Loop + CAPS + Flight #11.

Fast batched-A/B edition:
  - Warm-starts from v5 RecurrentAsymActorCritic (216.8M steps, OBS_DIM=81, GRU-128, PRIV_DIM=28)
    and fine-tunes with:
      1. Exact vectorized GPU KKT CBF-QP SafetyShield-in-the-loop (matching production
         `real/jetson/rl_policy_np.SafetyShield(mode='cbf_qp')`, randomized standoff 0.80-0.94 m).
      2. Flight #11 real-world degradations: sparse 6-10 m lidar sector dropouts, 1.2-3.5 s VIO
         holdover bursts + 0.25-0.85 m relock jump, and 3.485 V/cell battery voltage sag.
      3. CAPS Temporal & Spatial Action Smoothness Regularization (Mysore et al., ICRA 2021).
  - Evaluates ALL 4 frozen `.npz` policies (`baseline_90m_mlp`, `rd_v4_400m_mlp`,
    `rd_v5_217m_gru`, `rd_v6_cbf_caps_gru`) IN ONE SINGLE BATCHED GPU ROLLOUT PER SUITE
    (4x-6x faster than serial evaluation, identical exact metrics + smoothness telemetry!).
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, "/content/rl_work/data", "/content/rl_work/src"):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from rlnav import evaluate as EV  # noqa: E402
from rlnav import general_layouts as GL  # noqa: E402
from rlnav.ppo import RunningNorm  # noqa: E402
import rd_env as RE  # noqa: E402
import rd_v5_gru_env as RV5  # noqa: E402
import rd_v5_train_colab as V5T  # noqa: E402
import rd_v6_cbf_env as RV6  # noqa: E402


class TorchGRUFromNpz(object):
    """Exact GPU PyTorch mirror of exported gru_v5/gru_v6 `.npz`."""

    def __init__(self, path, device):
        with np.load(path) as d:
            arch = str(d["arch"].item()) if "arch" in d else "mlp"
            assert arch in ("gru_v5", "gru_v6"), "unexpected arch %r" % (arch,)
            dev = torch.device(device)
            self.dev = dev
            self.mean = torch.as_tensor(d["obs_mean"], dtype=torch.float32, device=dev)
            self.std = torch.as_tensor(np.maximum(d["obs_std"], 0.25), dtype=torch.float32, device=dev)
            self.enc_w = torch.as_tensor(d["enc_w"], dtype=torch.float32, device=dev)
            self.enc_b = torch.as_tensor(d["enc_b"], dtype=torch.float32, device=dev)
            self.gru_w_ih = torch.as_tensor(d["gru_w_ih"], dtype=torch.float32, device=dev)
            self.gru_b_ih = torch.as_tensor(d["gru_b_ih"], dtype=torch.float32, device=dev)
            self.gru_w_hh = torch.as_tensor(d["gru_w_hh"], dtype=torch.float32, device=dev)
            self.gru_b_hh = torch.as_tensor(d["gru_b_hh"], dtype=torch.float32, device=dev)
            self.head_w0 = torch.as_tensor(d["head_w0"], dtype=torch.float32, device=dev)
            self.head_b0 = torch.as_tensor(d["head_b0"], dtype=torch.float32, device=dev)
            self.head_w1 = torch.as_tensor(d["head_w1"], dtype=torch.float32, device=dev)
            self.head_b1 = torch.as_tensor(d["head_b1"], dtype=torch.float32, device=dev)
            self.h_dim = int(self.gru_w_hh.shape[1])

    def make_runner(self, n):
        h = torch.zeros(n, self.h_dim, device=self.dev)
        H = self.h_dim

        def run(obs):
            nonlocal h
            x = ((obs - self.mean) / self.std).clamp(-5.0, 5.0)
            e = torch.tanh(F.linear(x, self.enc_w, self.enc_b))
            gi = F.linear(e, self.gru_w_ih, self.gru_b_ih)
            gh = F.linear(h, self.gru_w_hh, self.gru_b_hh)
            r = torch.sigmoid(gi[:, :H] + gh[:, :H])
            z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
            n_g = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            h = (1.0 - z) * n_g + z * h
            eh = torch.cat([e, h], dim=-1)
            h0 = torch.tanh(F.linear(eh, self.head_w0, self.head_b0))
            return F.linear(h0, self.head_w1, self.head_b1).clamp(-1.0, 1.0)

        return run


def load_policy_factory(path, device):
    with np.load(path) as d:
        arch = str(d["arch"].item()) if "arch" in d else "mlp"
    if arch in ("gru_v5", "gru_v6"):
        g = TorchGRUFromNpz(path, device)
        return g.make_runner
    fn = EV.load_npz_policy(path, device=device)
    return lambda _n, _fn=fn: _fn


def _concat_pools(pools):
    return {k: np.concatenate([p[k] for p in pools], axis=0) for k in pools[0]}


def eval_policies_batched(named_factories, pool, vmax, lidar, device, seed, cfg_kw,
                          env_kind="nav", shield_mode="none", standoff=0.92):
    """Evaluate K policies simultaneously in ONE batched GPU env rollout (identical seeds & worlds!)."""
    K = len(named_factories)
    n_one = len(pool["nseg"])
    big_pool = _concat_pools([pool] * K)
    n_tot = n_one * K

    if env_kind == "nav":
        from rlnav.env import Cfg as NavCfg, DT as NAV_DT, NavEnv
        c = NavCfg(n=n_tot, device=device, **(cfg_kw or {}))
        env = NavEnv.__new__(NavEnv)
        env.fixed_layout = np.arange(n_tot)
        NavEnv.__init__(env, big_pool, c, seed=seed)
        env.fixed_layout = np.arange(n_tot)
        env.reset_all()
        env.vmax[:] = vmax
        env.lidar_on[:] = lidar
        L = env.P["length"].float()
        env.tlim[:] = ((25.0 + 2.5 * L / vmax) / NAV_DT).long()
        fam_names = GL.FAMILY_NAMES
    elif env_kind == "v6":
        kw = dict(cfg_kw or {})
        kw["use_geodesic"] = False
        kw["shield_train_p"] = 0.0
        c = RV6.RDV6Cfg(n=n_tot, device=device, **kw)
        env = RV6.RDV6Env.__new__(RV6.RDV6Env)
        env.fixed_layout = np.arange(n_tot)
        RV6.RDV6Env.__init__(env, big_pool, c, seed=seed, geo_fields=None)
        env.fixed_layout = np.arange(n_tot)
        env.reset_all()
        env.vmax[:] = vmax
        env.lidar_on[:] = lidar
        L = env.P["length"].float()
        env.tlim[:] = ((28.0 + 2.8 * L / vmax) / RE.DT).long()
        fam_names = RE.RD_FAMILY_NAMES
    else:
        kw = dict(cfg_kw or {})
        kw["use_geodesic"] = False
        kw["shield_train_p"] = 0.0
        c = RV5.RDV5Cfg(n=n_tot, device=device, **kw)
        env = RV5.RDV5Env.__new__(RV5.RDV5Env)
        env.fixed_layout = np.arange(n_tot)
        RV5.RDV5Env.__init__(env, big_pool, c, seed=seed, geo_fields=None)
        env.fixed_layout = np.arange(n_tot)
        env.reset_all()
        env.vmax[:] = vmax
        env.lidar_on[:] = lidar
        L = env.P["length"].float()
        env.tlim[:] = ((28.0 + 2.8 * L / vmax) / RE.DT).long()
        fam_names = RE.RD_FAMILY_NAMES

    runners = [fac(n_one) for _, fac in named_factories]
    dev = env.dev
    obs = env.obs()
    alive = torch.ones(n_tot, dtype=torch.bool, device=dev)
    out_succ = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    out_crash = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    out_lost = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    out_to = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    out_minclr = torch.zeros(n_tot, dtype=torch.float32, device=dev)

    prev_a = torch.zeros(n_tot, RE.ACT_DIM, device=dev)
    da_l1_sum = torch.zeros(n_tot, device=dev)
    da_l2_sum = torch.zeros(n_tot, device=dev)
    act_e_sum = torch.zeros(n_tot, device=dev)
    step_cnt = torch.zeros(n_tot, device=dev)

    leg_shield = (RE.make_exact_shielded_policy(lambda o: act_raw_buf[0], hard_standoff=standoff,
                                                soft_inflation=1.62, brake_gain=0.80, repulse_speed=0.21)
                  if shield_mode == "legacy" else None)
    act_raw_buf = [None]

    steps = 0
    while steps < 20000:
        if (steps & 7) == 0 and not alive.any():
            break
        with torch.no_grad():
            acts = [runners[k](obs[k * n_one:(k + 1) * n_one]) for k in range(K)]
            a = torch.cat(acts, dim=0).clamp(-1.0, 1.0)
            if shield_mode == "cbf_qp":
                al_idx = alive.nonzero(as_tuple=False).squeeze(1)
                if al_idx.numel() > 0:
                    oa = obs[al_idx]
                    vm = (oa[:, 13] * RV6.VMAX_REF).clamp(min=1e-6)
                    vh = a[al_idx] * vm[:, None]
                    vn = vh.norm(dim=1, keepdim=True)
                    vh = vh * torch.clamp(vm[:, None] / vn.clamp(min=1e-6), max=1.0)
                    dr = oa[:, 16:48] * RV6.DEPTH_MAX
                    dr = torch.where(oa[:, 16:48] >= 0.999, torch.full_like(dr, 10.0), dr.clamp(max=10.0))
                    lr = oa[:, 48:80] * RV6.LIDAR_MAX
                    lr = torch.where((oa[:, 48:80] >= 0.999) | (oa[:, 80:81] < 0.5),
                                     torch.full_like(lr, 10.0), lr.clamp(max=10.0))
                    vh_s = RV6.cbf_qp_torch(vh, torch.cat([dr, lr], dim=1), vm, hard_standoff=standoff)
                    a[al_idx] = (vh_s / vm[:, None]).clamp(-1.0, 1.0)
            elif shield_mode == "legacy":
                al_idx = alive.nonzero(as_tuple=False).squeeze(1)
                if al_idx.numel() > 0:
                    act_raw_buf[0] = a[al_idx]
                    a[al_idx] = leg_shield(obs[al_idx])

        a = torch.where(alive[:, None], a, torch.zeros_like(a))
        af = alive.float()
        if steps > 0:
            da = a - prev_a
            da_l1_sum = da_l1_sum + da.abs().mean(dim=1) * af
            da_l2_sum = da_l2_sum + (da * da).sum(dim=1) * af
        act_e_sum = act_e_sum + (a * a).sum(dim=1) * af
        step_cnt = step_cnt + af
        prev_a = a

        obs, _, done, trunc, info = env.step(a)
        steps += 1
        end = (done | trunc) & alive
        out_succ = torch.where(end, info["success"], out_succ)
        out_crash = torch.where(end, info["crash"], out_crash)
        out_lost = torch.where(end, info["lost"], out_lost)
        out_to = torch.where(end, info["timeout"], out_to)
        out_minclr = torch.where(end, info["minclr"], out_minclr)
        alive = alive & ~end

    results = {}
    for k, (name, _) in enumerate(named_factories):
        s0, s1 = k * n_one, (k + 1) * n_one
        res = V5T._summarize_eval(
            out_succ[s0:s1], out_crash[s0:s1], out_lost[s0:s1], out_to[s0:s1], out_minclr[s0:s1],
            pool, fam_names,
        )
        cnt = max(1.0, float(step_cnt[s0:s1].sum().item()))
        res["mean_abs_da"] = round(float(da_l1_sum[s0:s1].sum().item() / cnt), 5)
        res["rms_da"] = round(math.sqrt(float(da_l2_sum[s0:s1].sum().item() / cnt)), 5)
        res["mean_act_energy"] = round(float(act_e_sum[s0:s1].sum().item() / cnt), 5)
        results[name] = res
    return results


def eval_all_policies_ab(named_factories, epool_gen, epool_rd, epool_narrow, fc, device):
    """Run all 13 benchmark suites across all K policies simultaneously in batched GPU rollouts."""
    base_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=2.5, wind_p=0.5, drift_lo=0.01, drift_hi=0.04)
    drift_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=3.5, wind_p=0.7,
                    est_bias_hi=0.80, est_bias_p=1.0, drift_lo=0.02, drift_hi=0.06)
    byst_kw = dict(fc=fc, wind_hi=3.0, wind_p=0.6, est_bias_hi=0.60, est_bias_p=0.6,
                   drift_lo=0.01, drift_hi=0.05, dyn_p=1.0, dyn_v_lo=0.45, dyn_v_hi=1.25,
                   lidar_drop_p=0.0, glare_patch_p=0.04, vel_bias_sig=0.04, relock_jump_p=0.0, low_table_p=0.0)
    low_table_kw = dict(fc=fc, wind_hi=2.8, wind_p=0.5, est_bias_hi=0.50, est_bias_p=0.5,
                        drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.04,
                        vel_bias_sig=0.03, relock_jump_p=0.0, low_table_p=1.0)
    f11_kw = dict(fc=fc, wind_hi=3.2, wind_p=0.65, est_bias_hi=0.80, est_bias_p=0.85,
                  drift_lo=0.02, drift_hi=0.06, dyn_p=0.35, low_table_p=0.35,
                  lidar_drop_p=0.008, glare_patch_p=0.08, vel_bias_sig=0.06, relock_jump_p=0.003,
                  sparse_lidar_p=1.0, sparse_drop_lo=0.35, sparse_drop_hi=0.60,
                  vio_hold_p=0.007, batt_sag_p=1.0, batt_sag_lo=0.74, batt_sag_hi=0.84)
    narrow_kw = dict(fc=fc, wind_hi=2.5, wind_p=0.5, est_bias_hi=0.50, est_bias_p=0.5,
                     drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, low_table_p=0.0)

    suites = [
        ("v1_lidar", epool_gen, 1.0, True, 5, base_kw, "nav", "none", 0.92),
        ("v1_drift", epool_gen, 1.0, True, 6, drift_kw, "nav", "none", 0.92),
        ("v07_rth", epool_gen, 0.7, True, 7, drift_kw, "nav", "none", 0.92),
        ("v1_depth", epool_gen, 1.0, False, 8, base_kw, "nav", "none", 0.92),
        ("v1_lidar_cbf92", epool_gen, 1.0, True, 5, base_kw, "nav", "cbf_qp", 0.92),
        ("v1_drift_cbf92", epool_gen, 1.0, True, 6, drift_kw, "nav", "cbf_qp", 0.92),
        ("v07_rth_cbf92", epool_gen, 0.7, True, 7, drift_kw, "nav", "cbf_qp", 0.92),
        ("v1_lidar_cbf80", epool_gen, 1.0, True, 5, base_kw, "nav", "cbf_qp", 0.80),
        ("v1_lidar_leg92", epool_gen, 1.0, True, 5, base_kw, "nav", "legacy", 0.92),
        ("narrow_cbf92", epool_narrow, 1.0, True, 31, narrow_kw, "v5", "cbf_qp", 0.92),
        ("bystanders_cbf92", epool_rd, 1.0, True, 21, byst_kw, "v5", "cbf_qp", 0.92),
        ("low_tables_cbf92", epool_rd, 1.0, True, 24, low_table_kw, "v5", "cbf_qp", 0.92),
        ("flight11_sparse_sag", epool_rd, 1.0, True, 41, f11_kw, "v6", "none", 0.92),
        ("flight11_sparse_sag_cbf92", epool_rd, 1.0, True, 41, f11_kw, "v6", "cbf_qp", 0.92),
    ]

    per_policy = {name: {} for name, _ in named_factories}
    for s_name, pl, vm, lid, sd, kw, ek, sm, so in suites:
        t_s = time.time()
        res_map = eval_policies_batched(named_factories, pl, vm, lid, device, sd, kw, ek, sm, so)
        for pname, r in res_map.items():
            per_policy[pname][s_name] = r
        summary_line = " | ".join("%s=%.3f/%.3f" % (pn.split("_")[0] + "_" + pn.split("_")[1], res_map[pn]["success"], res_map[pn]["crash"]) for pn, _ in named_factories)
        print("[ab-suite %-26s %4.1fs] %s" % (s_name, time.time() - t_s, summary_line), flush=True)
    return per_policy


def v6_composite_score(r):
    def term(k, w_c=2.0):
        return r[k]["success"] - w_c * r[k]["crash"]
    smooth_pen = 0.25 * r["v1_lidar"].get("rms_da", 0.0)
    return float(
        0.14 * term("v1_lidar", 1.8)
        + 0.12 * term("v1_drift", 1.8)
        + 0.14 * term("v1_lidar_cbf92", 2.5)
        + 0.12 * term("v1_drift_cbf92", 2.5)
        + 0.08 * term("v07_rth_cbf92", 2.5)
        + 0.08 * term("narrow_cbf92", 2.2)
        + 0.10 * term("bystanders_cbf92", 1.6)
        + 0.08 * term("low_tables_cbf92", 1.8)
        + 0.10 * term("flight11_sparse_sag_cbf92", 2.0)
        + 0.04 * term("v1_depth", 0.8)
        - smooth_pen
    )


class CapsRecurrentAsymPPO(V5T.RecurrentAsymPPO):
    """Recurrent Asymmetric PPO + CAPS (Mysore et al., ICRA 2021) Temporal & Spatial Smoothness."""

    def __init__(self, env, caps_lam_t=0.018, caps_lam_s=0.010, caps_noise_std=0.025, target_kl=0.022, **kw):
        super(CapsRecurrentAsymPPO, self).__init__(env, **kw)
        self.caps_lam_t = float(caps_lam_t)
        self.caps_lam_s = float(caps_lam_s)
        self.caps_noise_std = float(caps_noise_std)
        self.target_kl = float(target_kl)

    def update(self, frac):
        O, PR, A, LP, adv, ret, D_prev, H0 = self.collect()
        N = self.env.N
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        lr = self.lr0 * (0.15 + 0.425 * (1.0 + math.cos(math.pi * min(1.0, frac))))
        ent_c = self.ent0 + (self.ent1 - self.ent0) * min(1.0, frac)
        for g in self.opt.param_groups:
            g["lr"] = lr

        mb_n = max(1, N // self.mb)
        pl, vl, kl_s, cf_s, ct_s, cs_s, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        stop_early = False
        for _ in range(self.epochs):
            if stop_early:
                break
            perm = torch.randperm(N, device=self.dev)
            ep_kl, ep_n = 0.0, 0
            for s in range(0, N, mb_n):
                j = perm[s:s + mb_n]
                Oj, PRj, Dj, H0j = O[:, j], PR[:, j], D_prev[:, j], H0[j]
                mu, v = self.ac.eval_seq(Oj, PRj, Dj, H0j)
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

                if self.caps_lam_t > 0.0 and mu.shape[0] > 1:
                    valid_t = (1.0 - Dj[1:]).unsqueeze(-1)
                    d_mu_t = (mu[1:] - mu[:-1]) * valid_t
                    l_caps_t = (d_mu_t * d_mu_t).sum(-1).sum() / valid_t.sum().clamp(min=1.0)
                else:
                    l_caps_t = torch.zeros((), device=self.dev)

                if self.caps_lam_s > 0.0:
                    O_pert = Oj + self.caps_noise_std * torch.randn_like(Oj)
                    mu_pert, _ = self.ac.eval_seq(O_pert, PRj, Dj, H0j)
                    l_caps_s = ((mu - mu_pert) ** 2).sum(-1).mean()
                else:
                    l_caps_s = torch.zeros((), device=self.dev)

                loss = (pi_loss + self.vf_coef * v_loss - ent_c * ent
                        + self.caps_lam_t * l_caps_t + self.caps_lam_s * l_caps_s)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad)
                self.opt.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - (lp - LP[:, j])).mean().item()
                    cf = ((ratio - 1.0).abs() > self.clip).float().mean().item()
                pl += pi_loss.item()
                vl += v_loss.item()
                kl_s += approx_kl
                cf_s += cf
                ct_s += l_caps_t.item()
                cs_s += l_caps_s.item()
                nb += 1
                ep_kl += approx_kl
                ep_n += 1
            if self.target_kl > 0.0 and ep_n > 0 and (ep_kl / ep_n) > self.target_kl:
                stop_early = True
        return {
            "pi_loss": pl / nb, "v_loss": vl / nb, "kl": kl_s / nb, "clipfrac": cf_s / nb,
            "caps_t": ct_s / nb, "caps_s": cs_s / nb,
            "std": float(self.ac.log_std.exp().mean().item()), "lr": lr,
        }


def export_v6_npz(ck, out_path, meta=""):
    sd = ck["ac"]
    mean = ck["norm_mean"].numpy().astype(np.float32)
    std = np.maximum(np.sqrt(np.maximum(ck["norm_var"].numpy(), 0.0)).astype(np.float32), 0.25)
    np.savez(
        out_path,
        arch=np.array("gru_v6"),
        obs_mean=mean, obs_std=std, obs_clip=np.float32(5.0),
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


def verify_v6_numpy_parity(ck, npz_path):
    ac = V5T.RecurrentAsymActorCritic(
        RE.OBS_DIM, RV5.PRIV_DIM, ck["enc_dim"], ck["gru_dim"], ck["head_dim"], RE.ACT_DIM
    )
    ac.load_state_dict(ck["ac"])
    ac.eval()
    norm = RunningNorm(RE.OBS_DIM, torch.device("cpu"))
    norm.mean = ck["norm_mean"].clone()
    norm.var = ck["norm_var"].clone()
    norm.count = float(ck["norm_count"])

    with np.load(npz_path) as d:
        mean = d["obs_mean"].astype(np.float32)
        std = np.maximum(d["obs_std"].astype(np.float32), 0.25)
        enc_w, enc_b = d["enc_w"].astype(np.float32), d["enc_b"].astype(np.float32)
        w_ih, b_ih = d["gru_w_ih"].astype(np.float32), d["gru_b_ih"].astype(np.float32)
        w_hh, b_hh = d["gru_w_hh"].astype(np.float32), d["gru_b_hh"].astype(np.float32)
        h_w0, h_b0 = d["head_w0"].astype(np.float32), d["head_b0"].astype(np.float32)
        h_w1, h_b1 = d["head_w1"].astype(np.float32), d["head_b1"].astype(np.float32)

    H = int(w_hh.shape[1])
    h_np = np.zeros(H, dtype=np.float32)
    h_t = torch.zeros(1, H)
    rng = np.random.default_rng(20261219)
    seq = rng.normal(0.0, 2.5, size=(64, RE.OBS_DIM)).astype(np.float32)
    max_err = 0.0
    for k in range(64):
        with torch.no_grad():
            x_t = norm(torch.from_numpy(seq[k:k + 1]))
            mu_t, h_t, _ = ac.step_one(x_t, h_t, None)
            ref = mu_t.clamp(-1.0, 1.0).numpy()[0]
        x = np.clip((seq[k] - mean) / std, -5.0, 5.0)
        e = np.tanh(enc_w.dot(x) + enc_b)
        gi = w_ih.dot(e) + b_ih
        gh = w_hh.dot(h_np) + b_hh
        r = 1.0 / (1.0 + np.exp(-np.clip(gi[:H] + gh[:H], -20.0, 20.0)))
        z = 1.0 / (1.0 + np.exp(-np.clip(gi[H:2 * H] + gh[H:2 * H], -20.0, 20.0)))
        n_g = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h_np = ((1.0 - z) * n_g + z * h_np).astype(np.float32)
        eh = np.concatenate([e, h_np])
        got = np.clip(h_w1.dot(np.tanh(h_w0.dot(eh) + h_b0)) + h_b1, -1.0, 1.0)
        max_err = max(max_err, float(np.abs(ref - got).max()))
    assert max_err < 1e-5, "v6 GRU NumPy parity failed: max_err=%.3e" % max_err
    return max_err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=float, default=2.65e8)
    ap.add_argument("--n-envs", type=int, default=8192)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=7.5e-5)
    ap.add_argument("--clip", type=float, default=0.16)
    ap.add_argument("--ent", type=float, default=0.0006)
    ap.add_argument("--ent-final", type=float, default=0.00015)
    ap.add_argument("--caps-t", type=float, default=0.018)
    ap.add_argument("--caps-s", type=float, default=0.010)
    ap.add_argument("--pool", type=int, default=4000)
    ap.add_argument("--pool-seed", type=int, default=2036)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--n-eval-rd", type=int, default=200)
    ap.add_argument("--resume", default="/content/rl_work/src/ckpt_in.pt")
    ap.add_argument("--resume-std", type=float, default=0.095)
    ap.add_argument("--compare-baseline", default="/content/rl_work/data/general_nav_policy.npz")
    ap.add_argument("--compare-v4", default="/content/rl_work/data/rd_v4_400m.npz")
    ap.add_argument("--compare-v5", default="/content/rl_work/data/rd_v5_gru_policy.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=106)
    ap.add_argument("--time-limit", type=float, default=0.16)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fc = RE.load_kakute_fc()
    gpu_name = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU"
    print("[rd_v6] Device=%s (%s) | n_envs=%d target=%.1fM | CAPS=(t=%.3f,s=%.3f) | CBF-QP + Flight11" % (
        a.device, gpu_name, a.n_envs, a.steps / 1e6, a.caps_t, a.caps_s), flush=True)

    t_pool = time.time()
    fam_w = [1.15, 1.0, 1.0, 2.0, 1.15, 1.80]
    pool = RE.rd_pool(a.pool, a.pool_seed, family_weights=fam_w)
    epool_gen = GL.general_pool(a.n_eval, 9999)
    epool_rd = RE.rd_pool(a.n_eval_rd, 20270)
    epool_narrow = RE.rd_pool(a.n_eval_rd, 20299, family_weights=[0, 0, 0, 0, 0, 1])
    print("[rd_v6] Pools built in %.1fs (train=%d, gen=%d, rd=%d, narrow=%d)" % (
        time.time() - t_pool, a.pool, a.n_eval, a.n_eval_rd, a.n_eval_rd), flush=True)

    t_geo = time.time()
    geo = RE.build_geodesic_fields_gpu(pool, device=a.device, grid_size=44, n_iters=110, batch_size=128)
    print("[rd_v6] Geodesic fields built in %.1fs" % (time.time() - t_geo), flush=True)

    cfg = RV6.RDV6Cfg(
        n=a.n_envs, device=a.device, fc=fc,
        lidar_p=0.82, low_table_p=0.45, dyn_p=0.55,
        shield_mode="cbf_qp", shield_train_p=0.50,
        shield_so_lo=0.80, shield_so_hi=0.94,
        sparse_lidar_p=0.45, vio_hold_p=0.004, batt_sag_p=0.40,
        w_cbf=2.2, w_sh_dev=0.14, w_da=0.014, w_energy=0.002, w_stagnate=0.002,
        use_geodesic=True,
    )
    env = RV6.RDV6Env(pool, cfg, seed=a.seed, geo_fields=geo)
    ppo = CapsRecurrentAsymPPO(
        env, enc_dim=128, gru_dim=128, head_dim=128,
        lr=a.lr, horizon=a.horizon, epochs=a.epochs, minibatches=a.minibatches,
        clip=a.clip, ent_coef=a.ent, ent_final=a.ent_final,
        caps_lam_t=a.caps_t, caps_lam_s=a.caps_s, device=a.device,
    )

    if a.resume and os.path.isfile(a.resume):
        ck_in = torch.load(a.resume, map_location=a.device)
        ppo.load(ck_in)
        if a.resume_std > 0:
            with torch.no_grad():
                ppo.ac.log_std.clamp_(min=math.log(a.resume_std), max=math.log(0.16))
        print("[rd_v6] Warm-started from %s at %.2fM steps (std=%.3f)" % (
            a.resume, ppo.steps / 1e6, float(ppo.ac.log_std.exp().mean().item())), flush=True)
    start_steps = ppo.steps

    fcsv = open(os.path.join(a.out, "curves.csv"), "w")
    w = csv.DictWriter(fcsv, ["steps", "wall_s", "sps", "ret", "success", "crash", "timeout", "minclr",
                              "pi_loss", "v_loss", "kl", "caps_t", "caps_s", "std", "lr"])
    w.writeheader()

    # Pure uninterrupted GPU training loop (no slow intermediate evals!)
    t_train = time.time()
    it = 0
    while ppo.steps < a.steps:
        frac = (ppo.steps - start_steps) / max(1.0, a.steps - start_steps)
        env.c.max_level = 4
        env.c.difficulty = 1.0
        t_it = time.time()
        st = ppo.update(frac)
        dt_it = max(1e-3, time.time() - t_it)
        ep = ppo.last_ep
        row = {
            "steps": ppo.steps, "wall_s": round(time.time() - t_train, 1),
            "sps": round(env.N * ppo.h_len / dt_it), "ret": round(ppo.last_ret, 4),
            "success": round(ep["success"], 4) if ep["success"] != "" else "",
            "crash": round(ep["crash"], 4) if ep["crash"] != "" else "",
            "timeout": round(ep["timeout"], 4) if ep["timeout"] != "" else "",
            "minclr": round(ep["minclr"], 4) if ep["minclr"] != "" else "",
            "pi_loss": round(st["pi_loss"], 5), "v_loss": round(st["v_loss"], 5),
            "kl": round(st["kl"], 5), "caps_t": round(st["caps_t"], 5), "caps_s": round(st["caps_s"], 5),
            "std": round(st["std"], 4), "lr": round(st["lr"], 6),
        }
        w.writerow(row)
        fcsv.flush()
        if it % 10 == 0:
            fmt = lambda x: ("%.2f" % x) if x != "" else " -  "
            print("%7.2fM %6.0f sps succ %s crash %s to %s clr %s caps(t=%.4f,s=%.4f) std %.2f kl %.4f" % (
                ppo.steps / 1e6, row["sps"], fmt(row["success"]), fmt(row["crash"]),
                fmt(row["timeout"]), fmt(row["minclr"]), st["caps_t"], st["caps_s"], st["std"], st["kl"]),
                flush=True)
        it += 1
        if a.time_limit > 0 and (time.time() - t_train) > a.time_limit * 3600.0:
            print("[rd_v6] Training wall limit %.2f h reached at %.2fM steps (%.1f min)" % (
                a.time_limit, ppo.steps / 1e6, (time.time() - t_train) / 60.0), flush=True)
            break
    fcsv.close()

    # Export trained v6 checkpoint + verify exact < 1e-5 64-step GRU NumPy parity
    ck_fin = ppo.state()
    torch.save(ck_fin, os.path.join(a.out, "best_ckpt.pt"))
    npz_path = os.path.join(a.out, "general_nav_v6_gru_policy.npz")
    export_v6_npz(ck_fin, npz_path, meta="rd_v6_gru128_cbfqp_caps_f11 %.1fM" % (ppo.steps / 1e6))
    parity_err = verify_v6_numpy_parity(ck_fin, npz_path)
    print("[rd_v6] Exported %s | 64-step GRU NumPy parity max_err=%.2e" % (npz_path, parity_err), flush=True)

    # Free training env VRAM before batched 4-policy A/B
    del env, ppo, geo
    if a.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Single batched GPU 4-policy A/B evaluation across ALL 14 suites!
    t_ab = time.time()
    named_facs = []
    for cname, cpath in (
        ("baseline_90m_mlp", a.compare_baseline),
        ("rd_v4_400m_mlp", a.compare_v4),
        ("rd_v5_217m_gru", a.compare_v5),
        ("rd_v6_cbf_caps_gru", npz_path),
    ):
        if cpath and os.path.isfile(cpath):
            named_facs.append((cname, load_policy_factory(cpath, a.device)))

    ab_compare = eval_all_policies_ab(named_facs, epool_gen, epool_rd, epool_narrow, fc, a.device)
    print("\n=== FINAL 4-POLICY BATCHED GPU A/B SUMMARY (%.1f min) ===" % ((time.time() - t_ab) / 60.0), flush=True)
    scores = {}
    for cname, rc in ab_compare.items():
        sc = v6_composite_score(rc)
        scores[cname] = round(sc, 4)
        print("  %-18s sc=%.4f | v1=%.3f/%.3f corr=%.2f | cbf92=%.3f/%.3f drift_c=%.3f/%.3f "
              "nar_c=%.3f/%.3f byst_c=%.3f/%.3f lt_c=%.3f/%.3f f11_c=%.3f/%.3f rms_da=%.4f" % (
                  cname, sc,
                  rc["v1_lidar"]["success"], rc["v1_lidar"]["crash"],
                  rc["v1_lidar"]["by_family"].get("corridor_bend", {}).get("success", 0.0),
                  rc["v1_lidar_cbf92"]["success"], rc["v1_lidar_cbf92"]["crash"],
                  rc["v1_drift_cbf92"]["success"], rc["v1_drift_cbf92"]["crash"],
                  rc["narrow_cbf92"]["success"], rc["narrow_cbf92"]["crash"],
                  rc["bystanders_cbf92"]["success"], rc["bystanders_cbf92"]["crash"],
                  rc["low_tables_cbf92"]["success"], rc["low_tables_cbf92"]["crash"],
                  rc["flight11_sparse_sag_cbf92"]["success"], rc["flight11_sparse_sag_cbf92"]["crash"],
                  rc["v1_lidar"]["rms_da"]), flush=True)

    # Re-stamp npz meta with exact final metrics
    r_v6 = ab_compare["rd_v6_cbf_caps_gru"]
    export_v6_npz(
        ck_fin, npz_path,
        meta="rd_v6_gru128_cbfqp_caps_f11(sc=%.3f,v1=%.2f/%.2f,cbf92=%.2f/%.2f,f11=%.2f/%.2f,da=%.3f) %.0fM" % (
            scores["rd_v6_cbf_caps_gru"],
            r_v6["v1_lidar"]["success"], r_v6["v1_lidar"]["crash"],
            r_v6["v1_lidar_cbf92"]["success"], r_v6["v1_lidar_cbf92"]["crash"],
            r_v6["flight11_sparse_sag_cbf92"]["success"], r_v6["flight11_sparse_sag_cbf92"]["crash"],
            r_v6["v1_lidar"]["rms_da"], ck_fin["steps"] / 1e6,
        ),
    )

    summary = {
        "date": "2026-12-19",
        "arch": "gru_v6 (81->128->GRU128->skip256->128->2, Asymmetric Critic 237->256->256->1, CBF-QP + CAPS + Flight11)",
        "device": "%s (%s)" % (a.device, gpu_name),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "start_steps": int(start_steps),
        "total_steps": int(ck_fin["steps"]),
        "numpy_parity_64step_max_err": parity_err,
        "caps": {"lambda_t": a.caps_t, "lambda_s": a.caps_s},
        "scores": scores,
        "fc": fc,
        "ab_compare": ab_compare,
    }
    with open(os.path.join(a.out, "rd_v6_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print("[rd_v6] DONE in %.2f min | scores=%s" % (summary["wall_min"], scores), flush=True)


if __name__ == "__main__":
    main()
