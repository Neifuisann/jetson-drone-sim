#!/usr/bin/env python3
"""Massive GPU Domain-Randomized Multi-Seed A/B Robustness Benchmark (Colab T4/L4/A100/H100).

Benchmarks Baseline (`general_nav_policy.npz`) vs Candidate (`rd_nav_policy.npz`) across:
  1. Official unmodified `EVAL_SEED=9999` general-purpose benchmark (`n=200 x 3 seeds`, `rlnav/env.py`)
     — Raw + SafetyShield (0.72 / 0.80 / 0.92 m)
  2. Massive `16,000+` randomized indoor courses (`2 seeds x 1,000 worlds` per suite x `9` stress suites)
     covering: clean general, heavy drift + wind, 0.7 m/s RTH, 1.5 m/s agile, dynamic bystanders
     (`log27`), sensor blackouts + 11-deg D430 pitch-down + glare + OU vel bias (`log25/26/27`),
     100% narrow pillar corridors, extreme combined hazards, and complete lidar-off fallback!
  3. Exact numerical parity check between PyTorch `make_exact_shielded_policy` and Jetson NumPy
     `real/jetson/rl_policy_np.SafetyShield` (if `rl_policy_np.py` is supplied via `--data`).

Usage via rl/colab_run.py:
  python3 rl/colab_run.py --gpu T4 --session rd-stress-ab-t4 \
    --script rd_stress_bench.py \
    --data rl/rd_env.py \
    --data rl/general_nav_policy.npz \
    --data rl/runs/2026-12-17_colab_rd/run_v2/rd_nav_policy.npz \
    --data real/jetson/rl_policy_np.py \
    --out rl/runs/2026-12-17_colab_rd/stress_ab \
    -- --worlds 1000 --seeds 2
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, "/content/rl_work/data", "/content/rl_work/src"):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from rlnav import evaluate as EV  # noqa: E402
from rlnav import general_layouts as GL  # noqa: E402
import rd_env as RE  # noqa: E402


def verify_shield_parity(device):
    """Verify PyTorch `make_exact_shielded_policy` matches Jetson `rl_policy_np.SafetyShield`."""
    try:
        import rl_policy_np as rp
    except ImportError:
        return {"checked": False, "reason": "rl_policy_np.py not in data dir"}

    rng = np.random.default_rng(20261217)
    n = 512
    obs_np = np.zeros((n, RE.OBS_DIM), dtype=np.float32)
    obs_np[:, 13] = rng.uniform(0.25, 0.70, size=n)  # vmax / 3.0 -> 0.75..2.1 m/s
    # Mix clear (1.0) and close obstacles (0.08..0.95)
    d_raw = rng.uniform(0.08, 1.25, size=(n, RE.N_DEPTH)).astype(np.float32)
    l_raw = rng.uniform(0.08, 1.25, size=(n, RE.N_LIDAR)).astype(np.float32)
    obs_np[:, 16:48] = np.clip(d_raw, 0.0, 1.0)
    obs_np[:, 48:80] = np.clip(l_raw, 0.0, 1.0)
    obs_np[:, 80] = (rng.random(n) < 0.85).astype(np.float32)
    raw_act = rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)

    raw_t = torch.as_tensor(raw_act, device=device)
    obs_t = torch.as_tensor(obs_np, device=device)
    sh_t = RE.make_exact_shielded_policy(lambda o: raw_t, hard_standoff=0.92, soft_inflation=1.62,
                                         brake_gain=0.80, repulse_speed=0.21, corridor_half_deg=23.0)
    got_t = sh_t(obs_t).cpu().numpy()

    sh_np = rp.SafetyShield(hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80,
                            repulse_speed=0.21, corridor_half_deg=23.0)
    ref_list = []
    for i in range(n):
        vmax = float(obs_np[i, 13] * RE.VMAX_REF)
        vh0 = rp.action_to_vel(raw_act[i], vmax)
        db = np.where(obs_np[i, 16:48] >= 0.999, np.inf, obs_np[i, 16:48] * RE.DEPTH_MAX)
        lb = (np.where(obs_np[i, 48:80] >= 0.999, np.inf, obs_np[i, 48:80] * RE.LIDAR_MAX)
              if obs_np[i, 80] >= 0.5 else None)
        vh_s, _, _, _ = sh_np.filter_vel(vh0, db, lb, vmax=vmax)
        ref_list.append(np.clip(vh_s / max(vmax, 1e-6), -1.0, 1.0))
    ref_np = np.stack(ref_list).astype(np.float32)
    max_err = float(np.abs(got_t - ref_np).max())
    p99_err = float(np.percentile(np.abs(got_t - ref_np), 99))
    return {"checked": True, "n": n, "max_err": max_err, "p99_err": p99_err, "pass": max_err < 2e-3}


def eval_rd_gpu_fast(fn, pool, vmax, lidar, device, seed, cfg_kw):
    """Zero-sync GPU vectorized evaluation of RDEnv (bit-for-bit identical outcomes, 5-10x faster)."""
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
    out_t = torch.zeros(n, dtype=torch.long, device=dev)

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
        out_t = torch.where(end, info["t"], out_t)
        alive = alive & ~end

    succ = out_succ.cpu().numpy()
    crash = out_crash.cpu().numpy()
    lost = out_lost.cpu().numpy()
    to = out_to.cpu().numpy()
    mclr = out_minclr.cpu().numpy()
    ts = out_t.cpu().numpy() * RE.DT
    fam = np.asarray(pool["family"]) if "family" in pool else np.full(n, -1)
    return succ, crash, lost, to, mclr, ts, fam


def concat_pools(pools):
    """Concatenate a list of layout pools along axis 0 for single-launch GPU evaluation."""
    return {k: np.concatenate([p[k] for p in pools], axis=0) for k in pools[0]}


def summarize_slice(succ, crash, lost, to, mclr, ts, fam, family_names):
    mclr_s = mclr[succ]
    ts_s = ts[succ]
    out = {
        "n": int(len(succ)),
        "success": round(float(succ.mean()), 4),
        "crash": round(float(crash.mean()), 4),
        "lost": round(float(lost.mean()), 4),
        "timeout": round(float(to.mean()), 4),
        "minclr_med_success": round(float(np.median(mclr_s)), 4) if mclr_s.size else float("nan"),
        "minclr_p10_success": round(float(np.percentile(mclr_s, 10)), 4) if mclr_s.size else float("nan"),
        "minclr_p05_all": round(float(np.percentile(mclr, 5)), 4) if mclr.size else float("nan"),
        "time_med_s": round(float(np.median(ts_s)), 2) if ts_s.size else float("nan"),
    }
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
    if by_fam:
        out["by_family"] = by_fam
    return out


def eval_nav_multiseed_fast(fn, pool, vmax, lidar, device, seeds, cfg_kw):
    """Evaluate `len(seeds)` independent rollouts of `pool` in ONE GPU-batched NavEnv launch."""
    from rlnav.env import Cfg as NavCfg, DT as NAV_DT, NavEnv
    n_one = len(pool["nseg"])
    k_s = len(seeds)
    big_pool = concat_pools([pool] * k_s)
    n_tot = n_one * k_s
    c = NavCfg(n=n_tot, device=device, **(cfg_kw or {}))
    env = NavEnv.__new__(NavEnv)
    env.fixed_layout = np.arange(n_tot)
    NavEnv.__init__(env, big_pool, c, seed=int(seeds[0]))
    env.fixed_layout = np.arange(n_tot)
    env.reset_all()
    env.vmax[:] = vmax
    env.lidar_on[:] = lidar
    L = env.P["length"].float()
    env.tlim[:] = ((25.0 + 2.5 * L / vmax) / NAV_DT).long()

    dev = env.dev
    obs = env.obs()
    alive = torch.ones(n_tot, dtype=torch.bool, device=dev)
    out_succ = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    out_crash = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    out_lost = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    out_to = torch.zeros(n_tot, dtype=torch.bool, device=dev)
    out_minclr = torch.zeros(n_tot, dtype=torch.float32, device=dev)
    out_t = torch.zeros(n_tot, dtype=torch.long, device=dev)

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
        out_t = torch.where(end, info["t"], out_t)
        alive = alive & ~end

    succ = out_succ.cpu().numpy()
    crash = out_crash.cpu().numpy()
    lost = out_lost.cpu().numpy()
    to = out_to.cpu().numpy()
    mclr = out_minclr.cpu().numpy()
    ts = out_t.cpu().numpy() * NAV_DT
    fam = np.asarray(big_pool["family"])
    runs = []
    for s_i in range(k_s):
        a0, a1 = s_i * n_one, (s_i + 1) * n_one
        runs.append(summarize_slice(succ[a0:a1], crash[a0:a1], lost[a0:a1], to[a0:a1],
                                    mclr[a0:a1], ts[a0:a1], fam[a0:a1], GL.FAMILY_NAMES))
    return agg_seeds(runs)


def eval_rd_multiseed_fast(fn, pools, vmax, lidar, device, seed, cfg_kw):
    """Evaluate all independent seed pools in ONE GPU-batched RDEnv launch."""
    sizes = [len(p["nseg"]) for p in pools]
    big_pool = concat_pools(pools)
    succ, crash, lost, to, mclr, ts, fam = eval_rd_gpu_fast(
        fn, big_pool, vmax=vmax, lidar=lidar, device=device, seed=seed, cfg_kw=cfg_kw)
    runs = []
    off = 0
    for sz in sizes:
        runs.append(summarize_slice(succ[off:off + sz], crash[off:off + sz], lost[off:off + sz],
                                    to[off:off + sz], mclr[off:off + sz], ts[off:off + sz],
                                    fam[off:off + sz], RE.RD_FAMILY_NAMES))
        off += sz
    return agg_seeds(runs)


def agg_seeds(runs):
    """Aggregate multi-seed dicts -> mean & half-spread."""
    keys = ("success", "crash", "timeout", "minclr_med_success", "minclr_p10_success", "minclr_p05_all")
    out = {"n_total": int(sum(r["n"] for r in runs)), "n_seeds": len(runs)}
    for k in keys:
        vals = [r[k] for r in runs if k in r and np.isfinite(r[k])]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[k + "_spread"] = round(float(0.5 * (max(vals) - min(vals))), 4) if len(vals) > 1 else 0.0
    if "by_family" in runs[0]:
        fams = {}
        for fn in runs[0]["by_family"]:
            fams[fn] = {
                "success": round(float(np.mean([r["by_family"][fn]["success"] for r in runs])), 4),
                "crash": round(float(np.mean([r["by_family"][fn]["crash"] for r in runs])), 4),
                "timeout": round(float(np.mean([r["by_family"][fn]["timeout"] for r in runs])), 4),
            }
        out["by_family"] = fams
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="/content/rl_work/data/general_nav_policy.npz")
    ap.add_argument("--candidate", default="/content/rl_work/data/rd_nav_policy.npz")
    ap.add_argument("--candidate2", default="", help="optional second candidate .npz (e.g. rd_v2_200m)")
    ap.add_argument("--candidate3", default="", help="optional third candidate .npz (e.g. rd_v3_320m)")
    ap.add_argument("--candidate-name", default="rd_v4_380m")
    ap.add_argument("--candidate2-name", default="rd_v2_200m")
    ap.add_argument("--candidate3-name", default="rd_v3_320m")
    ap.add_argument("--worlds", type=int, default=1000, help="worlds per seed per stress suite")
    ap.add_argument("--seeds", type=int, default=2, help="independent seeds per stress suite")
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fc = RE.load_kakute_fc()
    gpu_name = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU"
    print("[stress_ab] Device=%s (%s) | worlds=%d x %d seeds" % (a.device, gpu_name, a.worlds, a.seeds), flush=True)

    # 0. Verify SafetyShield Torch-vs-NumPy parity
    sh_parity = verify_shield_parity(a.device)
    print("[stress_ab] SafetyShield Torch-vs-NumPy parity: %s" % json.dumps(sh_parity), flush=True)

    # Load policies
    policies = {}
    if a.baseline and os.path.isfile(a.baseline):
        policies["baseline_90m"] = EV.load_npz_policy(a.baseline, device=a.device)
    if a.candidate2 and os.path.isfile(a.candidate2):
        policies[a.candidate2_name] = EV.load_npz_policy(a.candidate2, device=a.device)
    if a.candidate3 and os.path.isfile(a.candidate3):
        policies[a.candidate3_name] = EV.load_npz_policy(a.candidate3, device=a.device)
    if a.candidate and os.path.isfile(a.candidate):
        policies[a.candidate_name] = EV.load_npz_policy(a.candidate, device=a.device)
    assert policies, "No policy .npz files found!"

    # 1. Official unmodified EVAL_SEED=9999 (n=200 x 3 seeds, rlnav/env.py NavEnv)
    print("[stress_ab] Building official EVAL_SEED=9999 pool (n=200)...", flush=True)
    epool_9999 = GL.general_pool(200, 9999)
    base_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=2.5, wind_p=0.5, drift_lo=0.01, drift_hi=0.04)
    drift_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=3.5, wind_p=0.7,
                    est_bias_hi=0.80, est_bias_p=1.0, drift_lo=0.02, drift_hi=0.06)

    official_9999 = {}
    for pname, raw_fn in policies.items():
        official_9999[pname] = {}
        variants = [
            ("raw", raw_fn),
            ("sh72", RE.make_exact_shielded_policy(raw_fn, hard_standoff=0.72, soft_inflation=1.35, brake_gain=0.88, repulse_speed=0.18)),
            ("sh80", RE.make_exact_shielded_policy(raw_fn, hard_standoff=0.80, soft_inflation=1.45, brake_gain=0.85, repulse_speed=0.20)),
            ("sh92", RE.make_exact_shielded_policy(raw_fn, hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80, repulse_speed=0.21)),
        ]
        for vname, fn in variants:
            official_9999[pname][vname] = {}
            suites_9999 = [("v1_lidar", 1.0, True, base_kw), ("v1_drift", 1.0, True, drift_kw), ("v07_rth", 0.7, True, drift_kw)]
            if vname == "raw":
                suites_9999.append(("v1_depth", 1.0, False, base_kw))
            for sname, vmax, lidar, kw in suites_9999:
                official_9999[pname][vname][sname] = eval_nav_multiseed_fast(
                    fn, epool_9999, vmax=vmax, lidar=lidar, device=a.device, seeds=(5, 6, 7), cfg_kw=kw)
            print("[stress_ab] Official 9999 %-12s %-4s: v1=%.3f/%.3f drift=%.3f/%.3f rth=%.3f/%.3f" % (
                pname, vname,
                official_9999[pname][vname]["v1_lidar"]["success"], official_9999[pname][vname]["v1_lidar"]["crash"],
                official_9999[pname][vname]["v1_drift"]["success"], official_9999[pname][vname]["v1_drift"]["crash"],
                official_9999[pname][vname]["v07_rth"]["success"], official_9999[pname][vname]["v07_rth"]["crash"],
            ), flush=True)

    # 2. Massive Domain-Randomized Stress Suites (1,000 worlds x 2 seeds = 2,000 worlds/suite)
    t_p = time.time()
    pool_6fam = []
    for s in range(a.seeds):
        pool_6fam.append(RE.rd_pool(a.worlds, seed=31000 + s * 1000))
        print("[stress_ab] Built pool_6fam seed %d/%d (%.1fs)" % (s + 1, a.seeds, time.time() - t_p), flush=True)
    pool_narrow = []
    for s in range(a.seeds):
        pool_narrow.append(RE.rd_pool(a.worlds, seed=41000 + s * 1000, family_weights=[0, 0, 0, 0, 0, 1]))
        print("[stress_ab] Built pool_narrow seed %d/%d (%.1fs)" % (s + 1, a.seeds, time.time() - t_p), flush=True)
    print("[stress_ab] Built %d massive stress layouts in %.1fs" % (
        a.worlds * a.seeds * 2, time.time() - t_p), flush=True)

    stress_defs = [
        ("gen_clean_v1", pool_6fam, 1.0, True, dict(
            fc=fc, wind_hi=2.5, wind_p=0.5, est_bias_hi=0.0, est_bias_p=0.0,
            drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.0,
            vel_bias_sig=0.0, relock_jump_p=0.0, yaw_err_deg=1.5)),
        ("gen_heavy_drift", pool_6fam, 1.0, True, dict(
            fc=fc, wind_hi=3.8, wind_p=0.75, gust_hi=0.35, est_bias_hi=0.85, est_bias_p=1.0,
            drift_lo=0.02, drift_hi=0.06, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.0,
            vel_bias_sig=0.04, relock_jump_p=0.0, yaw_err_deg=2.5)),
        ("gen_rth_07", pool_6fam, 0.7, True, dict(
            fc=fc, wind_hi=3.5, wind_p=0.7, gust_hi=0.35, est_bias_hi=0.85, est_bias_p=1.0,
            drift_lo=0.02, drift_hi=0.06, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.0,
            vel_bias_sig=0.04, relock_jump_p=0.0, yaw_err_deg=2.5)),
        ("gen_fast_15", pool_6fam, 1.5, True, dict(
            fc=fc, wind_hi=3.0, wind_p=0.6, gust_hi=0.30, est_bias_hi=0.50, est_bias_p=0.5,
            drift_lo=0.01, drift_hi=0.05, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.0,
            vel_bias_sig=0.03, relock_jump_p=0.0, yaw_err_deg=2.0)),
        ("dyn_bystanders", pool_6fam, 1.0, True, dict(
            fc=fc, wind_hi=3.0, wind_p=0.6, est_bias_hi=0.60, est_bias_p=0.6,
            drift_lo=0.01, drift_hi=0.05, dyn_p=1.0, dyn_v_lo=0.45, dyn_v_hi=1.25,
            lidar_drop_p=0.0, glare_patch_p=0.04, vel_bias_sig=0.04, relock_jump_p=0.0)),
        ("sensor_blackouts", pool_6fam, 1.0, True, dict(
            fc=fc, wind_hi=3.5, wind_p=0.65, est_bias_hi=0.80, est_bias_p=0.8,
            drift_lo=0.02, drift_hi=0.06, dyn_p=0.0,
            lidar_drop_p=0.015, lidar_drop_min_s=0.8, lidar_drop_max_s=2.2,
            glare_patch_p=0.10, vel_bias_sig=0.08, relock_jump_p=0.004,
            yaw_err_deg=3.0, cam_pitch_lo_deg=-11.5, cam_pitch_hi_deg=-10.0)),
        ("narrow_pillar_only", pool_narrow, 1.0, True, dict(
            fc=fc, wind_hi=3.0, wind_p=0.6, est_bias_hi=0.70, est_bias_p=0.7,
            drift_lo=0.01, drift_hi=0.05, dyn_p=0.0, lidar_drop_p=0.004, glare_patch_p=0.05,
            vel_bias_sig=0.04, relock_jump_p=0.002)),
        ("extreme_combined", pool_6fam, 1.0, True, dict(
            fc=fc, wind_hi=4.0, wind_p=0.75, gust_hi=0.40, est_bias_hi=0.85, est_bias_p=1.0,
            drift_lo=0.02, drift_hi=0.06, yaw_err_deg=3.0, dyn_p=0.85, dyn_v_lo=0.45, dyn_v_hi=1.25,
            lidar_drop_p=0.014, lidar_drop_min_s=0.8, lidar_drop_max_s=2.2,
            glare_patch_p=0.10, vel_bias_sig=0.08, relock_jump_p=0.004,
            cam_pitch_lo_deg=-11.5, cam_pitch_hi_deg=-10.0)),
        ("lidar_off_depth", pool_6fam, 1.0, False, dict(
            fc=fc, wind_hi=2.5, wind_p=0.5, est_bias_hi=0.0, est_bias_p=0.0,
            drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.04,
            vel_bias_sig=0.02, relock_jump_p=0.0)),
    ]

    massive = {}
    total_flights = 0
    for pname, raw_fn in policies.items():
        massive[pname] = {}
        sh92 = RE.make_exact_shielded_policy(raw_fn, hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80, repulse_speed=0.21)
        sh80 = RE.make_exact_shielded_policy(raw_fn, hard_standoff=0.80, soft_inflation=1.45, brake_gain=0.85, repulse_speed=0.20)
        for vname, fn in (("raw", raw_fn), ("sh80", sh80), ("sh92", sh92)):
            massive[pname][vname] = {}
            for sname, pools, vmax, lidar, kw in stress_defs:
                if vname != "raw" and not lidar:
                    continue
                if vname == "sh80" and sname not in ("gen_clean_v1", "gen_heavy_drift", "narrow_pillar_only", "extreme_combined"):
                    continue
                agg = eval_rd_multiseed_fast(fn, pools, vmax, lidar, a.device, seed=100, cfg_kw=kw)
                total_flights += agg["n_total"]
                massive[pname][vname][sname] = agg
                print("[stress_ab] %-12s %-4s %-19s: succ=%.3f(+-%.3f) crash=%.3f to=%.3f p10=%.3f" % (
                    pname, vname, sname, agg["success"], agg["success_spread"], agg["crash"],
                    agg["timeout"], agg.get("minclr_p10_success", float("nan"))), flush=True)

    summary = {
        "date": "2026-12-17",
        "device": "%s (%s)" % (a.device, gpu_name),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "total_simulated_flights": int(total_flights + 200 * 3 * 10 * len(policies)),
        "worlds_per_suite": a.worlds * a.seeds,
        "shield_torch_vs_numpy_parity": sh_parity,
        "fc": fc,
        "official_eval_9999": official_9999,
        "massive_stress_ab": massive,
    }
    out_json = os.path.join(a.out, "stress_ab_summary.json")
    with open(out_json, "w") as fp:
        json.dump(summary, fp, indent=2)
    print("[stress_ab] DONE %d total flights in %.2f min -> %s" % (
        summary["total_simulated_flights"], summary["wall_min"], out_json), flush=True)


if __name__ == "__main__":
    main()
