"""PPO for rlnav.env.NavEnv: Gaussian MLP actor, separate MLP critic, running obs normalisation.

The actor is what rl/export.py writes to the .npz for real/jetson/rl_policy_np.Policy:
obs -> clip((obs - mean) / std, +-5) -> Linear-tanh-Linear-tanh-Linear -> mean action (clipped
to [-1, 1] at run time). Timeouts are bootstrapped with the critic (not counted as failures).
"""
import time

import numpy as np
import torch
import torch.nn as nn


STD_FLOOR = 0.25


class RunningNorm(object):
    def __init__(self, dim, device, clip=5.0):
        self.mean = torch.zeros(dim, device=device, dtype=torch.float64)
        self.var = torch.ones(dim, device=device, dtype=torch.float64)
        self.count = 1e-4
        self.clip = clip

    def update(self, x):
        x = x.double()
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    def std(self):
        # floor 0.25: every input is already scaled to about +-1, and the depth / lidar bins read
        # 1.0 (clear) almost always; with a 0.01 floor an obstacle drove them to the -5 clip and the
        # first policies froze next to obstacles (local_easy_v1, 2026-11-23)
        return torch.sqrt(self.var).clamp(min=STD_FLOOR)

    def __call__(self, x):
        return ((x - self.mean.float()) / self.std().float()).clamp(-self.clip, self.clip)


def mlp(i, h, o, out_scale=1.0):
    layers, d = [], i
    for w in h:
        lin = nn.Linear(d, w)
        nn.init.orthogonal_(lin.weight, gain=np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        d = w
    last = nn.Linear(d, o)
    nn.init.orthogonal_(last.weight, gain=out_scale)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*(layers + [last]))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256), log_std0=-1.2):
        super().__init__()
        self.pi = mlp(obs_dim, hidden, act_dim, 0.01)
        self.vf = mlp(obs_dim, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std0))

    def dist(self, x):
        return torch.distributions.Normal(self.pi(x), self.log_std.exp())


class PPO(object):
    def __init__(self, env, hidden=(256, 256), lr=3e-4, horizon=64, epochs=5, minibatches=4, gamma=0.99,
                 lam=0.95, clip=0.2, vf_coef=0.5, ent_coef=0.0, max_grad=0.5, device="cpu"):
        self.env = env
        self.dev = torch.device(device)
        self.ac = ActorCritic(env_obs_dim(env), 2, hidden).to(self.dev)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=lr, eps=1e-5)
        self.lr0 = lr
        self.norm = RunningNorm(env_obs_dim(env), self.dev)
        self.h, self.epochs, self.mb = horizon, epochs, minibatches
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.vf_coef, self.ent_coef, self.max_grad = vf_coef, ent_coef, max_grad
        self.hidden = hidden
        self.obs = env.reset_all()
        self.steps = 0
        self.ep_stats = []

    def collect(self):
        N, H, d = self.env.N, self.h, self.dev
        O = torch.zeros(H, N, self.obs.shape[1], device=d)
        A = torch.zeros(H, N, 2, device=d)
        LP = torch.zeros(H, N, device=d)
        R = torch.zeros(H, N, device=d)
        D = torch.zeros(H, N, device=d)
        V = torch.zeros(H + 1, N, device=d)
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
            R[k], D[k] = rew, (done | trunc).float()
            end = done | trunc
            if end.any():
                ei = end.nonzero().squeeze(1).cpu().numpy()
                inf = {k_: info[k_].cpu().numpy() for k_ in ("success", "crash", "lost", "timeout", "minclr", "t",
                                                                "vmax", "lidar", "lay", "gi")}
                for i in ei:
                    self.ep_stats.append({k_: float(inf[k_][i]) for k_ in inf})
            self.obs = obs
            if k % 16 == 0:
                self.norm.update(obs)
        with torch.no_grad():
            V[H] = self.ac.vf(self.norm(self.obs)).squeeze(1)
        adv = torch.zeros(H, N, device=d)
        last = torch.zeros(N, device=d)
        for k in reversed(range(H)):
            nonterm = 1.0 - D[k]
            delta = R[k] + self.gamma * V[k + 1] * nonterm - V[k]
            last = delta + self.gamma * self.lam * nonterm * last
            adv[k] = last
        ret = adv + V[:H]
        self.steps += N * H
        self.last_ret = R.mean().item()
        return O.flatten(0, 1), A.flatten(0, 1), LP.flatten(0, 1), adv.flatten(), ret.flatten(), V[:H].flatten()

    def update(self, frac, vf_only=False):
        for g in self.opt.param_groups:
            g["lr"] = self.lr0 * max(0.05, 1.0 - frac)
        O, A, LP, ADV, RET, V0 = self.collect()
        n = O.shape[0]
        mbs = n // self.mb
        st = {"pi_loss": 0.0, "v_loss": 0.0, "kl": 0.0, "clipfrac": 0.0}
        cnt = 0
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.dev)
            for j in range(self.mb):
                idx = perm[j * mbs:(j + 1) * mbs]
                if vf_only:
                    v = self.ac.vf(O[idx]).squeeze(1)
                    v_loss = 0.5 * ((v - RET[idx]) ** 2).mean()
                    loss = v_loss
                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad)
                    self.opt.step()
                    with torch.no_grad():
                        st["v_loss"] += v_loss.item()
                else:
                    adv = ADV[idx]
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    dist = self.ac.dist(O[idx])
                    lp = dist.log_prob(A[idx]).sum(1)
                    ratio = (lp - LP[idx]).exp()
                    l1 = ratio * adv
                    l2 = ratio.clamp(1 - self.clip, 1 + self.clip) * adv
                    pi_loss = -torch.min(l1, l2).mean()
                    v = self.ac.vf(O[idx]).squeeze(1)
                    v_clip = V0[idx] + (v - V0[idx]).clamp(-self.clip * 10, self.clip * 10)
                    v_loss = 0.5 * torch.max((v - RET[idx]) ** 2, (v_clip - RET[idx]) ** 2).mean()
                    ent = dist.entropy().sum(1).mean()
                    loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent
                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad)
                    self.opt.step()
                    with torch.no_grad():
                        st["pi_loss"] += pi_loss.item()
                        st["v_loss"] += v_loss.item()
                        st["kl"] += ((ratio - 1) - (lp - LP[idx])).mean().item()
                        st["clipfrac"] += ((ratio - 1).abs() > self.clip).float().mean().item()
                cnt += 1
        st = {k: v / cnt for k, v in st.items()}
        st["std"] = float(self.ac.log_std.exp().mean().item())
        return st

    def state(self):
        return {"ac": self.ac.state_dict(), "opt": self.opt.state_dict(),
                "norm_mean": self.norm.mean.cpu(), "norm_var": self.norm.var.cpu(),
                "norm_count": self.norm.count, "hidden": list(self.hidden), "steps": self.steps}

    def load(self, ck):
        self.ac.load_state_dict(ck["ac"])
        if "opt" in ck:
            self.opt.load_state_dict(ck["opt"])
        self.norm.mean = ck["norm_mean"].to(self.dev)
        self.norm.var = ck["norm_var"].to(self.dev)
        self.norm.count = ck["norm_count"]
        self.steps = ck.get("steps", 0)


def env_obs_dim(env):
    from .env import OBS_DIM
    return OBS_DIM


def export_npz(ck, path, meta=""):
    """Checkpoint -> .npz for rl_policy_np.Policy (actor only, float32)."""
    sd = ck["ac"]
    W, b = [], []
    i = 0
    while "pi.%d.weight" % i in sd:
        W.append(sd["pi.%d.weight" % i].cpu().numpy().astype(np.float32))
        b.append(sd["pi.%d.bias" % i].cpu().numpy().astype(np.float32))
        i += 2
    std = np.sqrt(ck["norm_var"].cpu().numpy()).clip(min=STD_FLOOR).astype(np.float32)
    out = {"obs_mean": ck["norm_mean"].cpu().numpy().astype(np.float32), "obs_std": std, "obs_clip": np.float32(5.0),
           "n_layers": np.int32(len(W)), "meta": np.array(meta)}
    for k in range(len(W)):
        out["W%d" % k] = W[k]
        out["b%d" % k] = b[k]
    np.savez(path, **out)
    return path


def timed(f):
    t0 = time.time()
    r = f()
    return r, time.time() - t0
