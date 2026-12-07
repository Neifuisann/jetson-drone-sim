#!/usr/bin/env python3
"""Train the navigation policy with PPO in the vectorised sim (rl/rlnav), evaluate, export.

  PYTHONPATH=rl/.torch python3 rl/train.py --steps 2e6 --n-envs 64 --out rl/runs/local_tiny     (laptop CPU)
  (Kaggle GPU: rl/kaggle/build.py bundles this into one script; see docs/rl-policy.md)

Writes to --out: curves.csv / curves.png (every update: return, success / crash rate of the
episodes that ended, losses), ckpt.pt (latest), eval_*.json (100 held-out layouts, deterministic
policy: vmax 1 m/s with lidar, 2 m/s with lidar, 1 m/s depth only), traj_*.png, policy.npz
(the actor for real/jetson/rl_policy_np.py).

Defaults and why:
  --n-envs 64 --horizon 64     CPU debugging size. On Kaggle's T4 the shipped run (rl-nav-t2) used
                               --n-envs 16384 --horizon 32 --minibatches 8 (524k samples per update,
                               ~74k steps/s): the GPU is bound by kernel launches, so more envs per
                               step is nearly free (2048 envs: 28k steps/s, 4096: 63k)
  --minibatches 4              8 with 16384 envs (65k samples per minibatch)
  --hidden 256 256             small enough for numpy on the Nano's CPU (0.07 ms on the laptop)
  --pool 12000                 training layouts (12000 x ~40 m, an equal share per level 0-4)
  curriculum                   level <= 4 x progress / 0.4 and disturbances (wind, drift, latency,
                               depth holes) scaled 0.3 -> 1 over the first 40 % of the steps
  --easy                       level 0 only, no disturbances: the "beats random" smoke test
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rlnav import layouts as LY  # noqa: E402
from rlnav import evaluate as EV  # noqa: E402
from rlnav.env import Cfg, NavEnv  # noqa: E402
from rlnav.ppo import PPO, export_npz  # noqa: E402


def random_policy(obs):
    return torch.rand(obs.shape[0], 2, device=obs.device) * 2 - 1


def evaluate(ppo, pool, out, tag, device, n_traj=12, kw=None):
    fn = EV.policy_from_ppo(ppo)
    allres = {}
    for name, vmax, lidar in (("v1_lidar", 1.0, True), ("v2_lidar", 2.0, True), ("v1_depth", 1.0, False)):
        summ, res, traj = EV.run(fn, pool, vmax=vmax, lidar=lidar, device=device, n_traj=n_traj, cfg_kw=kw)
        allres[name] = summ
        EV.dump(os.path.join(out, "eval_%s_%s.json" % (tag, name)), {"summary": summ, "episodes": res})
        if n_traj:
            EV.plot_traj(pool, traj, res, os.path.join(out, "traj_%s_%s.png" % (tag, name)), k=n_traj)
    return allres


def plot_curves(path_csv, path_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(path_csv)))
    if not rows:
        return
    x = np.array([float(r["steps"]) for r in rows]) / 1e6
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k, lab in (("success", "success"), ("crash", "contact"), ("lost", "lost"), ("timeout", "timeout")):
        y = np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
        ax[0].plot(x, y, label=lab)
    ax[0].set_ylabel("share of episodes ended")
    ax[0].legend()
    ax[0].set_ylim(0, 1)
    ax[1].plot(x, [float(r["ret"]) if r["ret"] != "" else np.nan for r in rows])
    ax[1].set_ylabel("mean reward per step")
    ax[2].plot(x, [float(r["level"]) for r in rows], label="max level")
    ax[2].plot(x, [float(r["difficulty"]) for r in rows], label="disturbance scale")
    ax[2].plot(x, [float(r["std"]) for r in rows], label="action std")
    ax[2].legend()
    for a in ax:
        a.set_xlabel("million steps")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_png, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=float, default=2e6)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--pool", type=int, default=12000)
    ap.add_argument("--pool-seed", type=int, default=1)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--easy", action="store_true")
    ap.add_argument("--curr-frac", type=float, default=0.4)
    ap.add_argument("--eval-every", type=float, default=0, help="steps between evaluations (0 = end only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume")
    ap.add_argument("--resume-std", type=float, default=0.18, help="min action std when resuming (0 = keep checkpoint)")
    ap.add_argument("--fc-preset", choices=("ap", "px4", "mixed"), default="ap")
    ap.add_argument("--est-bias", type=float, default=0.0, help="max initial pe offset (m) in --est-bias-p of episodes")
    ap.add_argument("--est-bias-p", type=float, default=0.35)
    ap.add_argument("--px4-p", type=float, default=0.5)
    ap.add_argument("--lidar-p", type=float, default=0.75)
    ap.add_argument("--drift-hi", type=float, default=0.04)
    ap.add_argument("--critic-warmup", type=float, default=0.0, help="steps of vf-only updates after resume")
    ap.add_argument("--resume-curr", action="store_true", help="ramp est_bias_p and px4_p from 0.4x to 1x over first 15%% of resumed steps")
    ap.add_argument("--keep-last", action="store_true", help="export final checkpoint instead of best eval")
    ap.add_argument("--time-limit", type=float, default=0, help="h of wall time, then stop and evaluate")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    levels = (0,) if a.easy else (0, 1, 2, 3, 4)
    pool = LY.pool(a.pool, a.pool_seed, levels=levels)
    epool = LY.pool(a.n_eval, EV.EVAL_SEED, levels=levels)
    print("pools: %d train, %d eval layouts in %.0f s; device %s" % (a.pool, a.n_eval, time.time() - t0, a.device), flush=True)
    kw = dict(difficulty=0.0, max_level=0) if a.easy else dict(
        fc_preset=a.fc_preset, est_bias_hi=a.est_bias, est_bias_p=a.est_bias_p,
        px4_p=a.px4_p, lidar_p=a.lidar_p, drift_hi=a.drift_hi, rand_tilt=True)
    cfg = Cfg(n=a.n_envs, device=a.device, **kw)
    env = NavEnv(pool, cfg, seed=a.seed)
    ppo = PPO(env, hidden=tuple(a.hidden), lr=a.lr, horizon=a.horizon, epochs=a.epochs, minibatches=a.minibatches,
              ent_coef=a.ent, device=a.device)
    if a.resume:
        ppo.load(torch.load(a.resume, map_location=a.device))
        if a.resume_std > 0:
            with torch.no_grad():
                ppo.ac.log_std.clamp_(min=math.log(a.resume_std))
    start_steps = ppo.steps
    meta = {"args": vars(a), "fc": cfg.fc, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    ekw = dict(difficulty=0.0) if a.easy else {}
    pkw = dict(fc_preset="px4", est_bias_hi=0.8, est_bias_p=1.0, drift_hi=0.06)

    def eval_score(r, rp=None):
        s1 = float(np.mean([v["success"] - 0.5 * v["crash"] for v in r.values()]))
        if rp is None:
            return s1
        s2 = float(np.mean([v["success"] - 0.5 * v["crash"] for v in rp.values()]))
        return 0.5 * (s1 + s2)

    best_score, best_ck = -1e9, None
    best_v1_score, best_v1_ck = (-1e9, -1e9), None

    def _clone(x):
        if hasattr(x, "clone"):
            return x.detach().cpu().clone()
        if isinstance(x, dict):
            return {k: _clone(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_clone(v) for v in x]
        if isinstance(x, tuple):
            return tuple(_clone(v) for v in x)
        return x

    def maybe_best(r, tag, rp=None):
        nonlocal best_score, best_ck, best_v1_score, best_v1_ck
        sc = eval_score(r, rp)
        v1_sc = None
        if rp is not None and "v1_lidar" in rp and "v1_lidar" in r:
            v1_sc = (rp["v1_lidar"]["success"] - 0.5 * rp["v1_lidar"]["crash"],
                     r["v1_lidar"]["success"] - 0.5 * r["v1_lidar"]["crash"])
        need_best = sc >= best_score
        need_v1 = v1_sc is not None and v1_sc >= best_v1_score
        if need_best or need_v1:
            ck_snap = _clone(ppo.state())
            if need_best:
                best_score = sc
                best_ck = ck_snap
                torch.save(best_ck, os.path.join(a.out, "best_ckpt.pt"))
                export_npz(best_ck, os.path.join(a.out, "best_policy.npz"),
                           meta="%s best(%s,%.3f) %.0fM steps hidden %s" % (
                               os.path.basename(a.out.rstrip("/")), tag, sc, ppo.steps / 1e6, a.hidden))
            if need_v1:
                best_v1_score = v1_sc
                best_v1_ck = ck_snap
                torch.save(best_v1_ck, os.path.join(a.out, "best_v1_lidar_ckpt.pt"))
                export_npz(best_v1_ck, os.path.join(a.out, "best_v1_lidar_policy.npz"),
                           meta="%s best_v1_lidar(%s,%.3f/%.3f) %.0fM steps hidden %s" % (
                               os.path.basename(a.out.rstrip("/")), tag, v1_sc[0], v1_sc[1], ppo.steps / 1e6, a.hidden))
        return sc

    # baseline: random actions (or resumed checkpoint) on the eval layouts
    if not a.resume:
        s_rand, _, _ = EV.run(random_policy, epool, vmax=1.0, lidar=True, device=a.device, cfg_kw=ekw)
        EV.dump(os.path.join(a.out, "eval_random_v1_lidar.json"), {"summary": s_rand})
        print("random policy: %s" % json.dumps(s_rand), flush=True)
    elif not a.easy:
        r0 = evaluate(ppo, epool, a.out, "init", a.device, n_traj=12, kw=ekw)
        rp0 = evaluate(ppo, epool, a.out, "init_px4_drift", a.device, n_traj=12, kw=pkw)
        sc0 = maybe_best(r0, "init", rp0)
        print("init eval (score %.3f): std=%s px4_drift=%s" % (
            sc0, json.dumps({k: (v["success"], v["crash"]) for k, v in r0.items()}),
            json.dumps({k: (v["success"], v["crash"]) for k, v in rp0.items()})), flush=True)

    f = open(os.path.join(a.out, "curves.csv"), "a")
    w = csv.DictWriter(f, ["steps", "wall_s", "sps", "ret", "success", "crash", "lost", "timeout", "minclr", "ep_len",
                           "n_ep", "level", "difficulty", "pi_loss", "v_loss", "kl", "clipfrac", "std"])
    if f.tell() == 0:
        w.writeheader()
    next_eval = (ppo.steps + a.eval_every) if a.eval_every else float("inf")
    t_start = time.time()
    it = 0
    while ppo.steps < a.steps:
        frac = ppo.steps / a.steps
        vf_only = (ppo.steps - start_steps) < a.critic_warmup
        lr_frac = max(0.0, ppo.steps - start_steps - a.critic_warmup) / max(1.0, a.steps - start_steps - a.critic_warmup)
        if not a.easy:
            cf = min(1.0, frac / a.curr_frac)
            env.c.max_level = min(4, int(5 * cf))
            env.c.difficulty = 0.3 + 0.7 * cf
            if a.resume and a.resume_curr:
                rc = min(1.0, (ppo.steps - start_steps) / max(1.0, 0.15 * (a.steps - start_steps)))
                env.c.est_bias_p = a.est_bias_p * (0.4 + 0.6 * rc)
                env.c.px4_p = a.px4_p * (0.4 + 0.6 * rc)
        t_it = time.time()
        rsum = []
        st = ppo.update(lr_frac, vf_only=vf_only)
        eps = ppo.ep_stats
        ppo.ep_stats = []
        n_ep = len(eps)
        M = lambda k: float(np.mean([e[k] for e in eps])) if eps else ""
        row = {"steps": ppo.steps, "wall_s": round(time.time() - t_start, 1),
               "sps": round(env.N * ppo.h / (time.time() - t_it)), "ret": "", "success": M("success"),
               "crash": M("crash"), "lost": M("lost"), "timeout": M("timeout"),
               "minclr": M("minclr"), "ep_len": M("t"), "n_ep": n_ep, "level": env.c.max_level,
               "difficulty": round(env.c.difficulty, 3)}
        row.update({k: round(v, 5) for k, v in st.items()})
        row["ret"] = round(float(ppo.last_ret), 4) if hasattr(ppo, "last_ret") else ""
        w.writerow(row)
        f.flush()
        if it % 10 == 0:
            print("%7.2fM  %5.0f sps  succ %s crash %s lost %s to %s  lvl %d diff %.2f  std %.2f kl %.4f" % (
                ppo.steps / 1e6, row["sps"], _f(row["success"]), _f(row["crash"]), _f(row["lost"]), _f(row["timeout"]),
                env.c.max_level, env.c.difficulty, st["std"], st["kl"]), flush=True)
        if it % 50 == 0:
            torch.save(ppo.state(), os.path.join(a.out, "ckpt.pt"))
            plot_curves(os.path.join(a.out, "curves.csv"), os.path.join(a.out, "curves.png"))
        if ppo.steps >= next_eval:
            tag = "%dM" % round(ppo.steps / 1e6)
            r = evaluate(ppo, epool, a.out, tag, a.device, n_traj=12, kw=ekw)
            rp = None if a.easy else evaluate(ppo, epool, a.out, "%s_px4_drift" % tag, a.device, n_traj=12, kw=pkw)
            sc = maybe_best(r, tag, rp)
            print("eval %s (score %.3f, best %.3f) std=%s px4=%s" % (
                tag, sc, best_score, json.dumps({k: (v["success"], v["crash"]) for k, v in r.items()}),
                json.dumps({k: (v["success"], v["crash"]) for k, v in (rp or {}).items()})), flush=True)
            next_eval += a.eval_every
        it += 1
        if a.time_limit and time.time() - t0 > a.time_limit * 3600:
            print("time limit", flush=True)
            break
    f.close()
    ck = ppo.state()
    torch.save(ck, os.path.join(a.out, "ckpt.pt"))
    plot_curves(os.path.join(a.out, "curves.csv"), os.path.join(a.out, "curves.png"))
    r = evaluate(ppo, epool, a.out, "final", a.device, kw=ekw)
    rp_fin = None if a.easy else evaluate(ppo, epool, a.out, "final_px4_drift", a.device, n_traj=12, kw=pkw)
    sc = maybe_best(r, "final", rp_fin)
    print("final eval (score %.3f, best %.3f): %s" % (sc, best_score, json.dumps(r, indent=1)), flush=True)
    if rp_fin is not None:
        print("final px4_drift eval: %s" % json.dumps({k: (v["success"], v["crash"]) for k, v in rp_fin.items()}), flush=True)
    exp_ck = ck if (a.keep_last or best_ck is None) else best_ck
    export_npz(exp_ck, os.path.join(a.out, "policy.npz"),
               meta="%s %.0fM steps hidden %s" % (os.path.basename(a.out.rstrip("/")), exp_ck["steps"] / 1e6, a.hidden))
    print("done in %.2f h" % ((time.time() - t0) / 3600), flush=True)


def _f(x):
    return "%.2f" % x if x != "" else " -  "


if __name__ == "__main__":
    main()
