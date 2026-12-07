"""Deterministic evaluation on held-out layouts (pool seed 999, never trained on)."""
import argparse
import json
import os
import sys

import numpy as np
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "rlnav"

from . import layouts as LY
from .env import Cfg, NavEnv, DT

EVAL_SEED = 999


def eval_pool(n=100):
    return LY.pool(n, EVAL_SEED)


def run(policy_fn, pool, vmax=1.0, lidar=True, device="cpu", seed=5, n_traj=0, cfg_kw=None):
    """policy_fn(obs tensor) -> action tensor (mean). Returns (summary, per-episode list, trajectories)."""
    n = len(pool["nseg"])
    n_traj = max(0, min(n_traj, n))
    c = Cfg(n=n, device=device, **(cfg_kw or {}))
    env = NavEnv.__new__(NavEnv)
    env.fixed_layout = np.arange(n)
    NavEnv.__init__(env, pool, c, seed=seed)
    env.fixed_layout = np.arange(n)
    env.reset_all()
    env.vmax[:] = vmax
    env.lidar_on[:] = lidar
    L = env.P["length"].float()
    env.tlim[:] = ((25.0 + 2.5 * L / vmax) / DT).long()
    obs = env.obs()
    alive = torch.ones(n, dtype=torch.bool, device=env.dev)
    res = [None] * n
    traj = [[] for _ in range(n_traj)]
    steps = 0
    while alive.any() and steps < 20000:
        with torch.no_grad():
            a = policy_fn(obs)
        a = torch.where(alive[:, None], a, torch.zeros_like(a))
        pe_before = env.pe.clone()
        obs, rew, done, trunc, info = env.step(a)
        steps += 1
        for i in range(n_traj):
            if alive[i]:
                traj[i].append((float(env.p[i, 0]), float(env.p[i, 1]), float(env.pe[i, 0]), float(env.pe[i, 1])))
        end = (done | trunc) & alive
        if end.any():
            for i in end.nonzero().squeeze(1).tolist():
                res[i] = {"lay": i, "success": bool(info["success"][i]), "crash": bool(info["crash"][i]),
                          "lost": bool(info["lost"][i]), "timeout": bool(info["timeout"][i]),
                          "minclr": float(info["minclr"][i]), "time_s": float(info["t"][i]) * DT,
                          "goals": int(info["gi"][i]), "n_goals": int(env.ngoal[i]),
                          "true_err": float(info["true_err"][i]), "est_err": float(info["est_err"][i]),
                          "level": int(pool["level"][i]), "contest": bool(pool["contest"][i]),
                          "length": float(pool["length"][i])}
            alive &= ~end
    ok = [r for r in res if r is not None]
    S = lambda k: float(np.mean([r[k] for r in ok])) if ok else float("nan")
    succ = [r for r in ok if r["success"]]
    summ = {"n": len(ok), "vmax": vmax, "lidar": lidar, "success": S("success"), "crash": S("crash"),
            "lost": S("lost"), "timeout": S("timeout"),
            "goal_frac": float(np.mean([r["goals"] / max(1, r["n_goals"] - 1) for r in ok])) if ok else float("nan"),
            "minclr_med_success": float(np.median([r["minclr"] for r in succ])) if succ else float("nan"),
            "minclr_p10_success": float(np.percentile([r["minclr"] for r in succ], 10)) if succ else float("nan"),
            "time_per_m_success": float(np.median([r["time_s"] / r["length"] for r in succ])) if succ else float("nan"),
            "true_err_success": float(np.median([r["true_err"] for r in succ])) if succ else float("nan"),
            "contest_success": float(np.mean([r["success"] for r in ok if r["contest"]] or [np.nan])),
            "route_success": float(np.mean([r["success"] for r in ok if not r["contest"]] or [np.nan]))}
    for lv in range(5):
        x = [r["success"] for r in ok if r["level"] == lv]
        if x:
            summ["success_l%d" % lv] = float(np.mean(x))
    return summ, ok, traj


def policy_from_ppo(ppo):
    def f(obs):
        return ppo.ac.pi(ppo.norm(obs)).clamp(-1, 1)
    return f


def plot_traj(pool, traj, res, path, k=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = min(k, len(traj))
    cols = 4
    rows = (k + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axs = np.atleast_1d(axs).ravel()
    for i in range(k):
        ax = axs[i]
        S = pool["segs"][i][:pool["nseg"][i]]
        for s in S:
            ax.plot([s[0], s[2]], [s[1], s[3]], "k-", lw=1)
        G = pool["goals"][i][:pool["ngoal"][i]]
        for g in G:
            if g[2] == 1:
                n = g[3:5]
                t = np.array([-n[1], n[0]])
                a, b = g[:2] - t * g[5], g[:2] + t * g[5]
                ax.plot([a[0], b[0]], [a[1], b[1]], "g-", lw=2, alpha=0.6)
                ax.arrow(g[0], g[1], n[0] * 0.8, n[1] * 0.8, head_width=0.25, color="g", alpha=0.6)
            else:
                ax.plot(g[0], g[1], "go" if g[2] == 0 else "g*", ms=8)
        T = np.array(traj[i]) if traj[i] else np.zeros((0, 4))
        if len(T):
            ax.plot(T[:, 0], T[:, 1], "b-", lw=1.2, label="true")
            ax.plot(T[:, 2], T[:, 3], "r:", lw=0.8, label="estimate")
        r = res[i] if i < len(res) else {}
        tag = "OK" if r.get("success") else ("CRASH" if r.get("crash") else ("lost" if r.get("lost") else "timeout"))
        ax.set_title("#%d L%d %s %s clr %.2f t %.0fs" % (i, r.get("level", -1), "contest" if r.get("contest") else "route",
                                                          tag, r.get("minclr", np.nan), r.get("time_s", np.nan)), fontsize=9)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
    for j in range(k, len(axs)):
        axs[j].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


SUITES = {
    "std": {},
    "px4_drift": dict(fc_preset="px4", est_bias_hi=0.8, est_bias_p=1.0, drift_hi=0.06),
    "px4_only": dict(fc_preset="px4", est_bias_hi=0.0, drift_hi=0.04),
    "drift_only": dict(fc_preset="ap", est_bias_hi=0.8, est_bias_p=1.0, drift_hi=0.06),
}

CASES = {
    "v1_lidar": (1.0, True),
    "v2_lidar": (2.0, True),
    "v1_depth": (1.0, False),
}


def load_ckpt_policy(path, device="cpu"):
    from .env import OBS_DIM
    from .ppo import ActorCritic, RunningNorm

    ck = torch.load(path, map_location=device)
    hidden = tuple(ck.get("hidden", [256, 256]))
    ac = ActorCritic(OBS_DIM, 2, hidden).to(device)
    ac.load_state_dict(ck["ac"])
    ac.eval()
    norm = RunningNorm(OBS_DIM, device)
    norm.mean = ck["norm_mean"].to(device)
    norm.var = ck["norm_var"].to(device)
    norm.count = ck["norm_count"]

    def fn(obs):
        return ac.pi(norm(obs)).clamp(-1, 1)

    return fn


def load_npz_policy(path, device="cpu"):
    d = np.load(path)
    mean = torch.as_tensor(d["obs_mean"], dtype=torch.float32, device=device)
    std = torch.as_tensor(d["obs_std"], dtype=torch.float32, device=device)
    clip = float(d["obs_clip"]) if "obs_clip" in d else 5.0
    n = int(d["n_layers"])
    W = [torch.as_tensor(d["W%d" % i], dtype=torch.float32, device=device) for i in range(n)]
    b = [torch.as_tensor(d["b%d" % i], dtype=torch.float32, device=device) for i in range(n)]

    def fn(obs):
        x = ((obs - mean) / std).clamp(-clip, clip)
        for i in range(n):
            x = x @ W[i].t() + b[i]
            if i < n - 1:
                x = torch.tanh(x)
        return x.clamp(-1, 1)

    return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="path to ckpt.pt")
    src.add_argument("--npz", help="path to exported policy.npz")
    ap.add_argument("--out", required=True, help="output directory for eval_*.json and traj_*.png")
    ap.add_argument("--tag", default="eval", help="filename prefix for eval_<tag>_*.json and traj_<tag>_*.png")
    ap.add_argument("--suites", nargs="+", default=None, choices=sorted(SUITES))
    ap.add_argument("--px4-only", action="store_true", help="ablation: fc_preset=px4, est_bias_hi=0.0, drift_hi=0.04")
    ap.add_argument("--drift-only", action="store_true",
                    help="ablation: fc_preset=ap, est_bias_hi=0.8, est_bias_p=1.0, drift_hi=0.06")
    ap.add_argument("--cases", nargs="+", default=["v1_lidar", "v2_lidar", "v1_depth"], choices=list(CASES))
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--n-traj", type=int, default=12)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.n_eval < 1:
        ap.error("--n-eval must be >= 1")
    a.n_traj = max(0, a.n_traj)

    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    suites = list(a.suites) if a.suites is not None else []
    if a.px4_only and "px4_only" not in suites:
        suites.append("px4_only")
    if a.drift_only and "drift_only" not in suites:
        suites.append("drift_only")
    if not suites:
        suites = ["std", "px4_drift"]

    fn = load_ckpt_policy(a.ckpt, a.device) if a.ckpt else load_npz_policy(a.npz, a.device)
    pool = eval_pool(a.n_eval)

    for suite in suites:
        subtag = a.tag if suite == "std" else "%s_%s" % (a.tag, suite)
        kw = SUITES[suite]
        for case in a.cases:
            vmax, lidar = CASES[case]
            summ, res, traj = run(fn, pool, vmax=vmax, lidar=lidar, device=a.device, seed=a.seed,
                                  n_traj=a.n_traj, cfg_kw=kw)
            jpath = os.path.join(a.out, "eval_%s_%s.json" % (subtag, case))
            dump(jpath, {"summary": summ, "episodes": res})
            if a.n_traj > 0:
                ppath = os.path.join(a.out, "traj_%s_%s.png" % (subtag, case))
                plot_traj(pool, traj, res, ppath, k=a.n_traj)
            print("%s %s: succ=%.2f crash=%.2f to=%.2f gf=%.2f clr_med=%.2f" % (
                subtag, case, summ["success"], summ["crash"], summ["timeout"],
                summ["goal_frac"], summ["minclr_med_success"]), flush=True)


if __name__ == "__main__":
    main()
