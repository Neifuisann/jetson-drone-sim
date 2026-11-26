"""Deterministic evaluation on held-out layouts (pool seed 999, never trained on)."""
import json

import numpy as np
import torch

from . import layouts as LY
from .env import Cfg, NavEnv, DT

EVAL_SEED = 999


def eval_pool(n=100):
    return LY.pool(n, EVAL_SEED)


def run(policy_fn, pool, vmax=1.0, lidar=True, device="cpu", seed=5, n_traj=0, cfg_kw=None):
    """policy_fn(obs tensor) -> action tensor (mean). Returns (summary, per-episode list, trajectories)."""
    n = len(pool["nseg"])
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
