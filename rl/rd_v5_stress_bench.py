#!/usr/bin/env python3
"""Massive 100,800-Flight Multi-Seed 3-Way GPU Stress A/B Sweep:
baseline_90m vs rd_v4_400m vs rd_v5_gru (including 3D-vFOV Sub-Lidar Low Tables!).

Loads ALL policies directly from their frozen exported `.npz` deployment artifacts
(`arch="mlp"` or `arch="gru_v5"`), verifies exact 64-step GRU Torch-vs-NumPy parity,
and evaluates across:
  1. Official unmodified `EVAL_SEED=9999` (`200 x 3 seeds = 600` worlds/cell, `rlnav/env.py`)
     - Raw + SafetyShield (0.72 / 0.80 / 0.92 m)
  2. 10 Massive Multi-Seed Domain-Randomized Stress Suites (`600 x 2 seeds = 1,200` worlds/cell):
     gen_clean_v1, gen_heavy_drift, gen_rth_07, gen_fast_15, dyn_bystanders,
     sensor_blackouts, narrow_pillar_only, extreme_combined, lidar_off_depth,
     AND low_tables_vfov (`0.65 m` sub-lidar tables + `1.29 m` D430 3D-vFOV close blind zone)!

Usage via rl/colab_run.py:
  python3 rl/colab_run.py --gpu T4 --session rd-v5-stress-ab-t4 \
    --script rd_v5_stress_bench.py \
    --data rl/rd_env.py --data rl/rd_v5_gru_env.py --data rl/rd_v5_policy_np.py \
    --data rl/sysid_kakute_h7_20261215.json \
    --data rl/general_nav_policy.npz \
    --data rl/runs/2026-12-17_colab_rd/staging/rd_v4_400m.npz \
    --data rl/runs/2026-12-17_colab_rd/run_v5_gru/rd_v5_gru_policy.npz \
    --out rl/runs/2026-12-17_colab_rd/stress_ab_v5 -- --worlds 600 --seeds 2
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, "/content/rl_work/data", "/content/rl_work/src"):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from rlnav import evaluate as EV  # noqa: E402
from rlnav import general_layouts as GL  # noqa: E402
import rd_env as RE  # noqa: E402
import rd_v5_gru_env as RV5  # noqa: E402
import rd_v5_policy_np as V5NP  # noqa: E402


class TorchGRUFromNpz(object):
    """Exact GPU PyTorch mirror of `rd_v5_policy_np.RecurrentPolicyNP` loaded directly from `.npz`."""

    def __init__(self, path, device):
        d = np.load(path)
        assert str(d["arch"].item()) == "gru_v5"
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
        d.close()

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
    d = np.load(path)
    arch = str(d["arch"].item()) if "arch" in d else "mlp"
    d.close()
    if arch == "gru_v5":
        g = TorchGRUFromNpz(path, device)
        return g.make_runner, g
    fn = EV.load_npz_policy(path, device=device)
    return (lambda _n, _fn=fn: _fn), None


def verify_gru_npz_torch_vs_numpy(npz_path, gru_torch, device):
    pol_np = V5NP.RecurrentPolicyNP(npz_path)
    pol_np.reset()
    runner = gru_torch.make_runner(1)
    rng = np.random.default_rng(20261218)
    seq = rng.normal(0.0, 2.5, size=(64, RE.OBS_DIM)).astype(np.float32)
    max_err = 0.0
    for k in range(64):
        with torch.no_grad():
            ref = runner(torch.as_tensor(seq[k:k + 1], device=device)).cpu().numpy()[0]
        got = pol_np(seq[k])
        max_err = max(max_err, float(np.abs(ref - got).max()))
    return {"checked": True, "steps": 64, "max_err": max_err, "pass": max_err < 1e-4}


def concat_pools(pools):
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


def agg_seeds(runs):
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


def eval_nav_multiseed_fast(fn_factory, pool, vmax, lidar, device, seeds, cfg_kw):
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

    fn = fn_factory(n_tot)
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


def eval_rd_multiseed_fast(fn_factory, pools, vmax, lidar, device, seed, cfg_kw, use_v5_env=False):
    sizes = [len(p["nseg"]) for p in pools]
    big_pool = concat_pools(pools)
    n = len(big_pool["nseg"])
    kw = dict(cfg_kw or {})
    kw["use_geodesic"] = False
    if use_v5_env:
        c = RV5.RDV5Cfg(n=n, device=device, **kw)
        env = RV5.RDV5Env.__new__(RV5.RDV5Env)
        env.fixed_layout = np.arange(n)
        RV5.RDV5Env.__init__(env, big_pool, c, seed=seed, geo_fields=None)
    else:
        c = RE.RDCfg(n=n, device=device, **kw)
        env = RE.RDEnv.__new__(RE.RDEnv)
        env.fixed_layout = np.arange(n)
        RE.RDEnv.__init__(env, big_pool, c, seed=seed, geo_fields=None)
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
    fam = np.asarray(big_pool["family"])
    runs = []
    off = 0
    for sz in sizes:
        runs.append(summarize_slice(succ[off:off + sz], crash[off:off + sz], lost[off:off + sz],
                                    to[off:off + sz], mclr[off:off + sz], ts[off:off + sz],
                                    fam[off:off + sz], RE.RD_FAMILY_NAMES))
        off += sz
    return agg_seeds(runs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="/content/rl_work/data/general_nav_policy.npz")
    ap.add_argument("--v4", default="/content/rl_work/data/rd_v4_400m.npz")
    ap.add_argument("--v5", default="/content/rl_work/data/rd_v5_gru_policy.npz")
    ap.add_argument("--worlds", type=int, default=600)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fc = RE.load_kakute_fc()
    gpu_name = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU"
    print("[v5_stress] Device=%s (%s) | worlds=%d x %d seeds" % (a.device, gpu_name, a.worlds, a.seeds), flush=True)

    policies = {}
    gru_parity = {}
    for pname, path in (("baseline_90m", a.baseline), ("rd_v4_400m", a.v4), ("rd_v5_gru", a.v5)):
        if path and os.path.isfile(path):
            fac, g_obj = load_policy_factory(path, a.device)
            policies[pname] = fac
            if g_obj is not None:
                gru_parity[pname] = verify_gru_npz_torch_vs_numpy(path, g_obj, a.device)
                print("[v5_stress] GRU Torch-vs-NumPy parity (%s): %s" % (pname, json.dumps(gru_parity[pname])), flush=True)
    assert policies, "No policy .npz files found!"

    # 1. Official unmodified EVAL_SEED=9999 (200 x 3 seeds = 600 worlds/cell)
    epool_9999 = GL.general_pool(200, 9999)
    base_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=2.5, wind_p=0.5, drift_lo=0.01, drift_hi=0.04)
    drift_kw = dict(fc_preset="px4", fc=fc, rand_tilt=True, wind_hi=3.5, wind_p=0.7,
                    est_bias_hi=0.80, est_bias_p=1.0, drift_lo=0.02, drift_hi=0.06)

    official_9999 = {}
    for pname, raw_f in policies.items():
        official_9999[pname] = {}
        variants = [
            ("raw", raw_f),
            ("sh72", lambda n, _f=raw_f: RE.make_exact_shielded_policy(_f(n), hard_standoff=0.72, soft_inflation=1.35, brake_gain=0.88, repulse_speed=0.18)),
            ("sh80", lambda n, _f=raw_f: RE.make_exact_shielded_policy(_f(n), hard_standoff=0.80, soft_inflation=1.45, brake_gain=0.85, repulse_speed=0.20)),
            ("sh92", lambda n, _f=raw_f: RE.make_exact_shielded_policy(_f(n), hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80, repulse_speed=0.21)),
        ]
        for vname, ffac in variants:
            official_9999[pname][vname] = {}
            suites = [("v1_lidar", 1.0, True, base_kw), ("v1_drift", 1.0, True, drift_kw), ("v07_rth", 0.7, True, drift_kw)]
            if vname == "raw":
                suites.append(("v1_depth", 1.0, False, base_kw))
            for sname, vmax, lidar, kw in suites:
                official_9999[pname][vname][sname] = eval_nav_multiseed_fast(
                    ffac, epool_9999, vmax=vmax, lidar=lidar, device=a.device, seeds=(5, 6, 7), cfg_kw=kw)
            cb = official_9999[pname][vname]["v1_lidar"]["by_family"]["corridor_bend"]
            print("[v5_stress] Official 9999 %-12s %-4s: v1=%.3f/%.3f drift=%.3f/%.3f rth=%.3f/%.3f corr=%.3f/%.3f" % (
                pname, vname,
                official_9999[pname][vname]["v1_lidar"]["success"], official_9999[pname][vname]["v1_lidar"]["crash"],
                official_9999[pname][vname]["v1_drift"]["success"], official_9999[pname][vname]["v1_drift"]["crash"],
                official_9999[pname][vname]["v07_rth"]["success"], official_9999[pname][vname]["v07_rth"]["crash"],
                cb["success"], cb["crash"]), flush=True)

    # 2. 10 Massive Domain-Randomized Stress Suites (incl. low_tables_vfov!)
    t_p = time.time()
    pool_6fam = []
    for s in range(a.seeds):
        pool_6fam.append(RE.rd_pool(a.worlds, seed=51000 + s * 1000))
        print("[v5_stress] Built pool_6fam seed %d/%d (%.1fs)" % (s + 1, a.seeds, time.time() - t_p), flush=True)
    pool_narrow = []
    for s in range(a.seeds):
        pool_narrow.append(RE.rd_pool(a.worlds, seed=61000 + s * 1000, family_weights=[0, 0, 0, 0, 0, 1]))
        print("[v5_stress] Built pool_narrow seed %d/%d (%.1fs)" % (s + 1, a.seeds, time.time() - t_p), flush=True)

    stress_defs = [
        ("gen_clean_v1", pool_6fam, 1.0, True, False, dict(
            fc=fc, wind_hi=2.5, wind_p=0.5, est_bias_hi=0.0, est_bias_p=0.0,
            drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.0,
            vel_bias_sig=0.0, relock_jump_p=0.0, yaw_err_deg=1.5)),
        ("gen_heavy_drift", pool_6fam, 1.0, True, False, dict(
            fc=fc, wind_hi=3.8, wind_p=0.75, gust_hi=0.35, est_bias_hi=0.85, est_bias_p=1.0,
            drift_lo=0.02, drift_hi=0.06, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.0,
            vel_bias_sig=0.04, relock_jump_p=0.0, yaw_err_deg=2.5)),
        ("gen_rth_07", pool_6fam, 0.7, True, False, dict(
            fc=fc, wind_hi=3.5, wind_p=0.7, gust_hi=0.35, est_bias_hi=0.85, est_bias_p=1.0,
            drift_lo=0.02, drift_hi=0.06, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.0,
            vel_bias_sig=0.04, relock_jump_p=0.0, yaw_err_deg=2.5)),
        ("gen_fast_15", pool_6fam, 1.5, True, False, dict(
            fc=fc, wind_hi=3.0, wind_p=0.6, gust_hi=0.30, est_bias_hi=0.50, est_bias_p=0.5,
            drift_lo=0.01, drift_hi=0.05, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.0,
            vel_bias_sig=0.03, relock_jump_p=0.0, yaw_err_deg=2.0)),
        ("dyn_bystanders", pool_6fam, 1.0, True, False, dict(
            fc=fc, wind_hi=3.0, wind_p=0.6, est_bias_hi=0.60, est_bias_p=0.6,
            drift_lo=0.01, drift_hi=0.05, dyn_p=1.0, dyn_v_lo=0.45, dyn_v_hi=1.25,
            lidar_drop_p=0.0, glare_patch_p=0.04, vel_bias_sig=0.04, relock_jump_p=0.0)),
        ("sensor_blackouts", pool_6fam, 1.0, True, False, dict(
            fc=fc, wind_hi=3.5, wind_p=0.65, est_bias_hi=0.80, est_bias_p=0.8,
            drift_lo=0.02, drift_hi=0.06, dyn_p=0.0,
            lidar_drop_p=0.015, lidar_drop_min_s=0.8, lidar_drop_max_s=2.2,
            glare_patch_p=0.10, vel_bias_sig=0.08, relock_jump_p=0.004,
            yaw_err_deg=3.0, cam_pitch_lo_deg=-11.5, cam_pitch_hi_deg=-10.0)),
        ("narrow_pillar_only", pool_narrow, 1.0, True, False, dict(
            fc=fc, wind_hi=3.0, wind_p=0.6, est_bias_hi=0.70, est_bias_p=0.7,
            drift_lo=0.01, drift_hi=0.05, dyn_p=0.0, lidar_drop_p=0.004, glare_patch_p=0.05,
            vel_bias_sig=0.04, relock_jump_p=0.002)),
        ("extreme_combined", pool_6fam, 1.0, True, False, dict(
            fc=fc, wind_hi=4.0, wind_p=0.75, gust_hi=0.40, est_bias_hi=0.85, est_bias_p=1.0,
            drift_lo=0.02, drift_hi=0.06, yaw_err_deg=3.0, dyn_p=0.85, dyn_v_lo=0.45, dyn_v_hi=1.25,
            lidar_drop_p=0.014, lidar_drop_min_s=0.8, lidar_drop_max_s=2.2,
            glare_patch_p=0.10, vel_bias_sig=0.08, relock_jump_p=0.004,
            cam_pitch_lo_deg=-11.5, cam_pitch_hi_deg=-10.0)),
        ("lidar_off_depth", pool_6fam, 1.0, False, False, dict(
            fc=fc, wind_hi=2.5, wind_p=0.5, est_bias_hi=0.0, est_bias_p=0.0,
            drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.04,
            vel_bias_sig=0.02, relock_jump_p=0.0)),
        ("low_tables_vfov", pool_6fam, 1.0, True, True, dict(
            fc=fc, wind_hi=2.8, wind_p=0.5, est_bias_hi=0.50, est_bias_p=0.5,
            drift_lo=0.01, drift_hi=0.04, dyn_p=0.0, lidar_drop_p=0.0, glare_patch_p=0.04,
            vel_bias_sig=0.03, relock_jump_p=0.0, low_table_p=1.0)),
    ]

    massive = {}
    total_flights = 0
    for pname, raw_f in policies.items():
        massive[pname] = {}
        sh80_f = lambda n, _f=raw_f: RE.make_exact_shielded_policy(_f(n), hard_standoff=0.80, soft_inflation=1.45, brake_gain=0.85, repulse_speed=0.20)
        sh92_f = lambda n, _f=raw_f: RE.make_exact_shielded_policy(_f(n), hard_standoff=0.92, soft_inflation=1.62, brake_gain=0.80, repulse_speed=0.21)
        for vname, ffac in (("raw", raw_f), ("sh80", sh80_f), ("sh92", sh92_f)):
            massive[pname][vname] = {}
            for sname, pools, vmax, lidar, use_v5, kw in stress_defs:
                if vname != "raw" and not lidar:
                    continue
                if vname == "sh80" and sname not in ("gen_clean_v1", "gen_heavy_drift", "narrow_pillar_only", "extreme_combined", "low_tables_vfov"):
                    continue
                agg = eval_rd_multiseed_fast(ffac, pools, vmax, lidar, a.device, seed=200, cfg_kw=kw, use_v5_env=use_v5)
                total_flights += agg["n_total"]
                massive[pname][vname][sname] = agg
                print("[v5_stress] %-12s %-4s %-19s: succ=%.3f(+-%.3f) crash=%.3f to=%.3f p10=%.3f" % (
                    pname, vname, sname, agg["success"], agg["success_spread"], agg["crash"],
                    agg["timeout"], agg.get("minclr_p10_success", float("nan"))), flush=True)

    summary = {
        "date": "2026-12-18",
        "device": "%s (%s)" % (a.device, gpu_name),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "total_simulated_flights": int(total_flights + 200 * 3 * 13 * len(policies)),
        "worlds_per_suite": a.worlds * a.seeds,
        "gru_torch_vs_numpy_parity": gru_parity,
        "fc": fc,
        "official_eval_9999": official_9999,
        "massive_stress_ab": massive,
    }
    out_json = os.path.join(a.out, "stress_ab_v5_summary.json")
    with open(out_json, "w") as fp:
        json.dump(summary, fp, indent=2)
    print("[v5_stress] DONE %d total flights in %.2f min -> %s" % (
        summary["total_simulated_flights"], summary["wall_min"], out_json), flush=True)


if __name__ == "__main__":
    main()
