#!/usr/bin/env python3
"""Train a general-purpose (non-competition) autonomous navigation + obstacle-avoidance + RTH
RL policy calibrated to real Dec 14-15 Kakute H7 / PX4 v1.18 flight dynamics.

Trained in vectorized PyTorch/CUDA (`rl/rlnav/env.py` + `rl/rlnav/general_layouts.py`) across
5 general-purpose 100%-BFS-solvable layout families:
  room_clutter, multi_room, u_trap_detour, corridor_bend, rth_return
(ZERO Bang-C contest layouts).

Exports pure-NumPy weights (`general_nav_policy.npz`, OBS_DIM=81, MLP 81-256-256-2 tanh,
< 0.15 ms forward pass on laptop / < 2 ms total step on Jetson Nano via real/jetson/rl_policy_np.py),
and benchmarks Raw RL vs RL + Safety Shield across held-out general & heavy-drift suites.

Usage (local CPU smoke test):
  PYTHONPATH=/home/neifui/Desktop/jetson/rl/.torch python3 rl/colab_general_nav.py \\
    --out /tmp/gen_nav_smoke --steps 1e5 --n-envs 64 --horizon 32 --pool 200 --n-eval 30

Usage (Colab A100 / L4 / T4 full run):
  python3 rl/colab_run.py --gpu auto --script colab_general_nav.py \\
    --out rl/runs/2026-12-16/colab_general_nav \\
    -- --steps 2.5e8 --n-envs 16384 --horizon 32 --minibatches 8 --pool 10000 --n-eval 200 --eval-every 5e7

Defaults and why:
  --n-envs 16384 --horizon 32 --minibatches 8  saturates CUDA GPU (~150-350k sps on L4/A100)
  --hidden 256 256                             fits Jetson Nano CPU (< 2 ms/step pure NumPy)
  --vmax-lo 0.55 --vmax-hi 2.0 --vmax-one-p 0.5  centers around Kakute H7 MPC_XY_VEL_MAX=1.0 m/s
  --est-bias 0.85 --est-bias-p 0.45 --drift-hi 0.06  matches real Dec 14-15 VIO drift envelope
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
from rlnav import evaluate as EV  # noqa: E402
from rlnav import general_layouts as GL  # noqa: E402
from rlnav.env import Cfg, DT, FC_PX4, NavEnv  # noqa: E402
from rlnav.ppo import PPO, export_npz  # noqa: E402


def load_kakute_fc(sysid_path=None):
    """Load Dec 14-15 SysID-calibrated Kakute H7 / PX4 v1.18 dynamics (fallback to FC_PX4)."""
    fc = dict(FC_PX4)
    cands = [sysid_path] if sysid_path else [
        os.path.join(HERE, "sysid_kakute_h7_20261215.json"),
        "/content/rl_work/src/sysid_kakute_h7_20261215.json",
        "/content/rl_work/data/sysid_kakute_h7_20261215.json",
    ]
    for p in cands:
        if p and os.path.isfile(p):
            d = json.load(open(p))
            rec = d.get("recommended_fc_px4_real") or {}
            for k in ("kp", "ki", "tau", "acc", "jerk", "delay", "tilt_deg", "c_drag"):
                if k in rec:
                    fc[k] = float(rec[k])
            fc["sysid_source"] = p
            break
    # Clamp jerk to physical PX4 MPC_JERK_AUTO=8.0 ceiling if SysID saw high jerk
    fc["jerk"] = min(fc.get("jerk", 8.0), 8.5)
    return fc


def make_shielded_policy(base_fn, hard_so=0.95, soft_inf=1.50, brake_k=0.85, repulse=0.18):
    """Wrap any torch policy_fn(obs)->act with a lightweight lidar/depth safety shield.

    Uses only the policy's own 81-dim observation (obs[16:48] depth, obs[48:80] lidar, obs[13] vmax,
    obs[80] lidar_on) — zero privileged info! Directly mirrors rl_policy_np.SafetyShield.
    """
    from rlnav.env import DEPTH_HALF, DEPTH_MAX, LIDAR_MAX, N_DEPTH, N_LIDAR, VMAX_REF

    depth_az = None
    lidar_az = None

    def shielded(obs):
        nonlocal depth_az, lidar_az
        dev = obs.device
        if depth_az is None or depth_az.device != dev:
            depth_az = torch.deg2rad(
                DEPTH_HALF - (torch.arange(N_DEPTH, device=dev, dtype=torch.float32) + 0.5) * (2 * DEPTH_HALF / N_DEPTH)
            )
            lidar_az = torch.deg2rad(
                -180.0 + (torch.arange(N_LIDAR, device=dev, dtype=torch.float32) + 0.5) * (360.0 / N_LIDAR)
            )
        act = base_fn(obs).clamp(-1.0, 1.0)
        vmax = (obs[:, 13] * VMAX_REF).clamp(min=0.2)
        cmd = act * vmax[:, None]
        # Combine depth (32 rays) + lidar (32 rays when present) into one (N, 64) polar obstacle bank
        dr = obs[:, 16:48] * DEPTH_MAX
        dr = torch.where(obs[:, 16:48] >= 0.999, torch.full_like(dr, 10.0), dr)
        lr = obs[:, 48:80] * LIDAR_MAX
        lr = torch.where((obs[:, 48:80] >= 0.999) | (obs[:, 80:81] < 0.5), torch.full_like(lr, 10.0), lr)
        ranges = torch.cat([dr, lr], dim=1)  # (N, 64)
        az = torch.cat([depth_az, lidar_az], dim=0)  # (64,)
        dx = torch.cos(az)[None, :]
        dy = torch.sin(az)[None, :]

        # Brake along commanded velocity direction
        spd = cmd.norm(dim=1)
        moving = spd > 1e-3
        ux = cmd[:, 0] / spd.clamp(min=1e-6)
        uy = cmd[:, 1] / spd.clamp(min=1e-6)
        along = dx * ux[:, None] + dy * uy[:, None]
        in_cone = along > 0.90
        room_c = torch.where(in_cone, ranges, torch.full_like(ranges, 10.0)).min(dim=1).values - hard_so
        side = (along > 0.05) & (ranges < soft_inf)
        room_s = torch.where(side, (ranges - hard_so) / along.clamp(min=0.05), torch.full_like(ranges, 10.0)).min(dim=1).values
        room = torch.minimum(room_c, room_s)
        safe_spd = torch.minimum(spd, (room * brake_k).clamp(min=0.0))
        cmd = torch.where(moving[:, None], torch.stack([ux, uy], dim=1) * safe_spd[:, None], cmd)

        # Hard pushback if inside hard_so
        near_r, near_i = ranges.min(dim=1)
        ar = torch.arange(obs.shape[0], device=dev)
        ndx = dx[0, near_i]
        ndy = dy[0, near_i]
        push = torch.stack([-ndx, -ndy], dim=1) * repulse
        cmd = torch.where((near_r < hard_so)[:, None], push, cmd)
        return (cmd / vmax[:, None]).clamp(-1.0, 1.0)

    return shielded


def eval_general(ppo, epool, fc, out, tag, device, n_traj=12, with_shield=False):
    raw_fn = EV.policy_from_ppo(ppo)
    base_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=2.5, wind_p=0.5, drift_lo=0.01, drift_hi=0.04)
    drift_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=3.5, wind_p=0.7,
                    est_bias_hi=0.80, est_bias_p=1.0, drift_lo=0.02, drift_hi=0.06)
    suites = [
        ("v1_lidar", 1.0, True, base_kw),
        ("v1_drift", 1.0, True, drift_kw),
        ("v07_rth", 0.7, True, drift_kw),
        ("v1_depth", 1.0, False, base_kw),
    ]
    res_all = {}
    for name, vmax, lidar, kw in suites:
        summ, eps, traj = EV.run(raw_fn, epool, vmax=vmax, lidar=lidar, device=device, n_traj=n_traj, cfg_kw=kw)
        # Add per-family breakdown
        fam = {}
        for fi, fname in enumerate(GL.FAMILY_NAMES):
            sub = [e for e in eps if int(epool["family"][e["lay"]]) == fi]
            if sub:
                fam[fname] = {
                    "n": len(sub),
                    "success": round(float(np.mean([e["success"] for e in sub])), 3),
                    "crash": round(float(np.mean([e["crash"] for e in sub])), 3),
                }
        summ["by_family"] = fam
        res_all[name] = summ
        EV.dump(os.path.join(out, "eval_%s_%s.json" % (tag, name)), {"summary": summ, "episodes": eps})
        if n_traj:
            EV.plot_traj(epool, traj, eps, os.path.join(out, "traj_%s_%s.png" % (tag, name)), k=n_traj)
        if with_shield and lidar:
            sh_fn = make_shielded_policy(raw_fn)
            s_sh, e_sh, _ = EV.run(sh_fn, epool, vmax=vmax, lidar=lidar, device=device, n_traj=0, cfg_kw=kw)
            res_all[name + "_shielded"] = s_sh
            EV.dump(os.path.join(out, "eval_%s_%s_shielded.json" % (tag, name)), {"summary": s_sh, "episodes": e_sh})
    return res_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sysid", help="path to sysid_kakute_h7_20261215.json")
    ap.add_argument("--steps", type=float, default=2.5e8)
    ap.add_argument("--n-envs", type=int, default=16384)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.002)
    ap.add_argument("--pool", type=int, default=10000)
    ap.add_argument("--pool-seed", type=int, default=2026)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--eval-every", type=float, default=5e7)
    ap.add_argument("--curr-frac", type=float, default=0.35)
    ap.add_argument("--resume", help="optional ckpt.pt to fine-tune from")
    ap.add_argument("--resume-std", type=float, default=0.22)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time-limit", type=float, default=0.0, help="wall-time cap in hours (0 = none)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fc = load_kakute_fc(a.sysid)
    print("Building general-purpose pools (train=%d, eval=%d, 0%% Bang-C)..." % (a.pool, a.n_eval), flush=True)
    pool = GL.general_pool(a.pool, a.pool_seed)
    epool = GL.general_pool(a.n_eval, 9999)
    print("Pools ready in %.1fs | device=%s (%s) | FC=%s" % (
        time.time() - t0, a.device,
        torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU",
        json.dumps(fc)), flush=True)

    cfg = Cfg(
        n=a.n_envs,
        device=a.device,
        fc_preset="px4",
        fc=fc,
        vmax_lo=0.55,
        vmax_hi=2.0,
        vmax_one_p=0.50,
        lat_lo=3,
        lat_hi=10,
        drift_lo=0.01,
        drift_hi=0.06,
        est_bias_hi=0.85,
        est_bias_p=0.45,
        wind_hi=3.5,
        wind_p=0.65,
        lidar_p=0.85,
        rand_fc=0.25,
        rand_tilt=True,
        hole_hi=0.08,
        speck_hi=0.01,
    )
    env = NavEnv(pool, cfg, seed=a.seed)
    ppo = PPO(
        env, hidden=tuple(a.hidden), lr=a.lr, horizon=a.horizon,
        epochs=a.epochs, minibatches=a.minibatches, ent_coef=a.ent, device=a.device,
    )
    if a.resume:
        ppo.load(torch.load(a.resume, map_location=a.device))
        ppo.steps = 0
        if a.resume_std > 0:
            with torch.no_grad():
                ppo.ac.log_std.clamp_(min=math.log(a.resume_std))

    meta = {
        "date": "2026-12-16",
        "kind": "general_purpose_px4_v118_non_competition",
        "families": list(GL.FAMILY_NAMES),
        "args": vars(a),
        "fc": fc,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
    }
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2)

    def score_eval(r):
        # Prioritize v1_lidar and v1_drift (heavy penalty on crashes)
        k1, k2, k3 = r["v1_lidar"], r["v1_drift"], r["v07_rth"]
        return float(
            0.40 * (k1["success"] - 0.8 * k1["crash"])
            + 0.40 * (k2["success"] - 0.8 * k2["crash"])
            + 0.20 * (k3["success"] - 0.8 * k3["crash"])
        )

    best_score = -1e9
    best_ck = None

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

    def maybe_best(r, tag):
        nonlocal best_score, best_ck
        sc = score_eval(r)
        if sc >= best_score:
            best_score = sc
            best_ck = _clone(ppo.state())
            torch.save(best_ck, os.path.join(a.out, "best_ckpt.pt"))
            export_npz(
                best_ck,
                os.path.join(a.out, "general_nav_policy.npz"),
                meta="general_px4_v118 best(%s,sc=%.3f,v1=%.2f/%.2f,drift=%.2f/%.2f) %.0fM" % (
                    tag, sc, r["v1_lidar"]["success"], r["v1_lidar"]["crash"],
                    r["v1_drift"]["success"], r["v1_drift"]["crash"], ppo.steps / 1e6,
                ),
            )
        return sc

    fcsv = open(os.path.join(a.out, "curves.csv"), "w")
    w = csv.DictWriter(fcsv, ["steps", "wall_s", "sps", "ret", "success", "crash", "lost", "timeout",
                              "minclr", "ep_len", "n_ep", "level", "difficulty", "pi_loss", "v_loss",
                              "kl", "clipfrac", "std"])
    w.writeheader()
    next_eval = a.eval_every if a.eval_every > 0 else float("inf")
    t_train = time.time()
    it = 0

    while ppo.steps < a.steps:
        frac = ppo.steps / max(1.0, a.steps)
        cf = min(1.0, frac / max(0.05, a.curr_frac))
        env.c.max_level = min(4, int(5 * cf))
        env.c.difficulty = 0.25 + 0.75 * cf
        t_it = time.time()
        st = ppo.update(frac)
        eps = ppo.ep_stats
        ppo.ep_stats = []
        M = lambda k: float(np.mean([e[k] for e in eps])) if eps else ""
        row = {
            "steps": ppo.steps,
            "wall_s": round(time.time() - t_train, 1),
            "sps": round(env.N * ppo.h / max(1e-3, time.time() - t_it)),
            "ret": round(float(ppo.last_ret), 4),
            "success": M("success"), "crash": M("crash"), "lost": M("lost"), "timeout": M("timeout"),
            "minclr": M("minclr"), "ep_len": M("t"), "n_ep": len(eps),
            "level": env.c.max_level, "difficulty": round(env.c.difficulty, 3),
        }
        row.update({k: round(v, 5) for k, v in st.items()})
        w.writerow(row)
        fcsv.flush()
        if it % 10 == 0:
            fmt = lambda x: ("%.2f" % x) if x != "" else " -  "
            print("%7.2fM  %6.0f sps  succ %s crash %s to %s  lvl %d diff %.2f  std %.2f kl %.4f" % (
                ppo.steps / 1e6, row["sps"], fmt(row["success"]), fmt(row["crash"]), fmt(row["timeout"]),
                env.c.max_level, env.c.difficulty, st["std"], st["kl"]), flush=True)
        if ppo.steps >= next_eval:
            tag = "%dM" % round(ppo.steps / 1e6)
            r = eval_general(ppo, epool, fc, a.out, tag, a.device, n_traj=12, with_shield=False)
            sc = maybe_best(r, tag)
            print("eval %s (sc=%.3f best=%.3f): v1=%.2f/%.2f drift=%.2f/%.2f rth=%.2f/%.2f depth=%.2f/%.2f" % (
                tag, sc, best_score,
                r["v1_lidar"]["success"], r["v1_lidar"]["crash"],
                r["v1_drift"]["success"], r["v1_drift"]["crash"],
                r["v07_rth"]["success"], r["v07_rth"]["crash"],
                r["v1_depth"]["success"], r["v1_depth"]["crash"]), flush=True)
            next_eval += a.eval_every
        it += 1
        if a.time_limit and (time.time() - t0) > a.time_limit * 3600.0:
            print("Reached wall time limit %.2f h" % a.time_limit, flush=True)
            break

    fcsv.close()
    ck_final = ppo.state()
    torch.save(ck_final, os.path.join(a.out, "ckpt.pt"))
    r_fin = eval_general(ppo, epool, fc, a.out, "final", a.device, n_traj=12, with_shield=True)
    sc_fin = maybe_best(r_fin, "final")
    # Also evaluate best_ckpt with safety shield if best != final
    if best_ck is not None and best_ck["steps"] != ck_final["steps"]:
        ppo.load(best_ck)
        r_best = eval_general(ppo, epool, fc, a.out, "best", a.device, n_traj=12, with_shield=True)
    else:
        r_best = r_fin

    summary = {
        "date": "2026-12-16",
        "device": "%s (%s)" % (a.device, meta["gpu"] or "CPU"),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "total_steps": int(ck_final["steps"]),
        "best_steps": int(best_ck["steps"]) if best_ck else int(ck_final["steps"]),
        "best_score": round(best_score, 4),
        "fc": fc,
        "best_eval": {k: {m: v[m] for m in ("success", "crash", "timeout", "minclr_med_success", "minclr_p10_success", "by_family") if m in v}
                      for k, v in r_best.items()},
    }
    with open(os.path.join(a.out, "general_nav_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print("DONE general_nav in %.2f min | best_score=%.3f | summary:\n%s" % (
        summary["wall_min"], best_score, json.dumps(summary["best_eval"], indent=2)), flush=True)


if __name__ == "__main__":
    main()
