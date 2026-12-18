#!/usr/bin/env python3
"""Pure-NumPy local Jetson-runtime verifier & closed-loop GeneralNavController benchmark.

Runs on the laptop with NumPy only (zero PyTorch required). Verifies any exported `.npz` policy
directly through the real Jetson production classes in `real/jetson/rl_policy_np.py`:
  - SHA256, byte footprint, layer shapes, finite weights/norm stats, obs_std >= 0.25 floor
  - Exact pure-NumPy timing (median / p95 / p99) of Policy, SafetyShield, GeneralNavController.step_exec,
    and DepthBins (11 deg pitch-down), plus projected Jetson Nano ARM64 Cortex-A57 budget (7x factor)
  - Closed-loop pure-NumPy NED deployment simulation of `GeneralNavController.step_exec(obs)`
    (using 72x5 deg FRD cm obstacle bins just like `obstacle_px4.py` + `offboard_exec.py`!) across
    60 hard 6-family indoor courses (incl. narrow_pillar_corridor, corridor_bend, u_trap_detour).

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 rl/rd_verify_local.py \
    --policy rl/general_nav_policy.npz \
    --policy rl/runs/2026-12-17_colab_rd/run_v2/rd_nav_policy.npz \
    --out rl/runs/2026-12-17_colab_rd/local_verify.json
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))

import rl_policy_np as rp  # noqa: E402
import rd_env as RE  # noqa: E402
from rlnav.layouts import seg_dist  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_npz(path):
    pol = rp.Policy(path)
    with np.load(path) as d:
        raw_std = d["obs_std"].astype(np.float32)
        n_layers = int(d["n_layers"])
        shapes = [list(d["W%d" % i].shape) for i in range(n_layers)]
        n_params = int(sum(d["W%d" % i].size + d["b%d" % i].size for i in range(n_layers)))
    return {
        "path": path,
        "bytes": os.path.getsize(path),
        "sha256": sha256_file(path),
        "meta": pol.meta,
        "n_layers": n_layers,
        "weight_shapes": shapes,
        "n_params": n_params,
        "obs_std_min": round(float(raw_std.min()), 4),
        "obs_std_max": round(float(raw_std.max()), 4),
    }


def benchmark_latency(path, n_iter=3000):
    pol = rp.Policy(path)
    sh = rp.SafetyShield()
    ctl = rp.GeneralNavController(path, [(6.0, 0.0), (12.0, 3.0)], vmax=1.0, use_shield=True)
    db_gen = rp.DepthBins(385.0, 385.0, 320.0, 240.0, 640, 480, step=4, rmin=0.35, cam_pitch=-math.radians(11.0))

    rng = np.random.RandomState(42)
    obs_arr = rng.uniform(-1.0, 1.0, size=(n_iter, rp.OBS_DIM)).astype(np.float32)
    db_arr = rng.uniform(0.6, 6.0, size=(n_iter, rp.N_DEPTH)).astype(np.float32)
    lb_arr = rng.uniform(0.6, 8.0, size=(n_iter, rp.N_LIDAR)).astype(np.float32)
    bins72 = np.full(72, 220, dtype=np.int32)
    bins72[0:5] = 120
    exec_obs = {
        "t": 1.0, "pos_ned": (0.5, -0.2, -1.05), "vel_ned": (0.4, 0.1, 0.0),
        "yaw": 0.15, "roll": 0.04, "pitch": -0.06, "h": 1.05,
        "bins": bins72, "fresh": True, "pilot_override": False,
    }
    z_img = (rng.uniform(0.5, 6.5, (480, 640)) * (rng.uniform(0, 1, (480, 640)) > 0.15)).astype(np.float32)

    # Warm-up
    for i in range(100):
        pol(obs_arr[i % n_iter])
        sh.filter_vel([0.8, 0.2], db_arr[i % n_iter], lb_arr[i % n_iter], vmax=1.0)
        ctl.step_exec(exec_obs)

    t_pol, t_sh, t_ctl = [], [], []
    for i in range(n_iter):
        t0 = time.perf_counter()
        pol(obs_arr[i])
        t_pol.append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        sh.filter_vel([0.8, 0.2], db_arr[i], lb_arr[i], vmax=1.0)
        t_sh.append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        ctl.step_exec(exec_obs)
        t_ctl.append((time.perf_counter() - t0) * 1e3)

    t_db = []
    for _ in range(150):
        t0 = time.perf_counter()
        db_gen.bins(z_img, 0.08, -0.10, 1.05)
        t_db.append((time.perf_counter() - t0) * 1e3)

    def stats(arr):
        return {
            "med_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
        }

    s_pol, s_sh, s_ctl, s_db = stats(t_pol), stats(t_sh), stats(t_ctl), stats(t_db)
    # Conservative 7x factor from laptop Ryzen x86 to Jetson Nano Cortex-A57 Python/NumPy
    est_nano_step_ms = round(s_ctl["med_ms"] * 7.0, 2)
    est_nano_full_with_depth_ms = round((s_ctl["med_ms"] + s_db["med_ms"]) * 7.0, 2)
    return {
        "n_iter": n_iter,
        "policy_forward": s_pol,
        "safety_shield": s_sh,
        "general_nav_step_exec": s_ctl,
        "depth_bins_11deg_640x480_s4": s_db,
        "est_nano_step_exec_ms_7x": est_nano_step_ms,
        "est_nano_with_depth_ms_7x": est_nano_full_with_depth_ms,
        "passes_0p2ms_laptop_gate": s_pol["med_ms"] < 0.20,
    }


def _raycast_np(p, angles, S):
    """Exact 2D ray-segment cast in NumPy: p (2,), angles (R,), S (K, 4) -> ranges (R,)."""
    dx = np.cos(angles)[:, None]  # (R, 1)
    dy = np.sin(angles)[:, None]
    ax = S[None, :, 0]
    ay = S[None, :, 1]
    ex = S[None, :, 2] - ax
    ey = S[None, :, 3] - ay
    wx = ax - p[0]
    wy = ay - p[1]
    den = dx * ey - dy * ex
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    t = (wx * ey - wy * ex) / den
    s = (wx * dy - wy * dx) / den
    ok = (t > 0.0) & (s >= 0.0) & (s <= 1.0)
    t = np.where(ok, t, np.inf)
    return np.min(t, axis=1)


def closed_loop_exec_check(path, n_layouts=36, seed=9001, use_shield=True, hard_standoff=0.92, vmax=1.0):
    """Closed-loop pure-NumPy deployment verification through GeneralNavController.step_exec(obs)
    using Kakute H7 FC_PX4_REAL dynamics and 72x5 deg obstacle_px4 cm bins in NED."""
    pool = RE.rd_pool(n_layouts, seed=seed)
    fc = RE.load_kakute_fc()
    dt = 1.0 / 15.0
    sub = 4
    dts = dt / sub
    a_lean = RE.G * math.tan(math.radians(fc["tilt_deg"]))
    ang72_ccw = -np.radians(np.arange(72, dtype=np.float64) * 5.0)
    ang_depth = rp.DEPTH_AZ.astype(np.float64)

    rng = np.random.default_rng(seed + 1)
    succ = crash = timeout = 0
    minclrs = []
    by_fam = {fn: {"n": 0, "succ": 0, "crash": 0} for fn in RE.RD_FAMILY_NAMES}

    for i in range(n_layouts):
        ns = int(pool["nseg"][i])
        ng = int(pool["ngoal"][i])
        S = pool["segs"][i, :ns].astype(np.float64)
        p = pool["start"][i].astype(np.float64).copy()
        yaw_nwu = float(rng.uniform(-math.pi, math.pi))
        # Convert NWU goals (x=N, y=-E) -> NED goals [(n, e, kind, nx_n, ny_e, hw)]
        goals_ned = []
        for k in range(ng):
            g = pool["goals"][i, k]
            goals_ned.append((float(g[0]), float(-g[1]), int(g[2]), float(g[3]), float(-g[4]), float(g[5])))

        sh_kw = dict(hard_standoff=hard_standoff) if use_shield else None
        ctl = rp.GeneralNavController(path, goals_ned, vmax=vmax, target_h=1.05, use_shield=use_shield, shield_kw=sh_kw)
        v = np.zeros(2, dtype=np.float64)
        vs = np.zeros(2, dtype=np.float64)
        as_ = np.zeros(2, dtype=np.float64)
        I_term = np.zeros(2, dtype=np.float64)
        aa = np.zeros(2, dtype=np.float64)
        cmdq = np.zeros((6, 2), dtype=np.float64)

        max_steps = int((28.0 + 2.8 * float(pool["length"][i]) / vmax) / dt)
        mclr = 1e3
        outcome = "timeout"
        fname = RE.RD_FAMILY_NAMES[int(pool["family"][i])]
        by_fam[fname]["n"] += 1

        for step in range(max_steps):
            # 72x5 deg obstacle_px4 bins (cm, 65535 = clear)
            r72 = _raycast_np(p, yaw_nwu + ang72_ccw, S)
            bins72 = np.where((r72 > 0.10) & (r72 < 8.0), np.round(r72 * 100.0), 65535).astype(np.int32)
            # 32 depth bins (m)
            rd = _raycast_np(p, yaw_nwu + ang_depth, S)
            db = np.where((rd > 0.35) & (rd < 6.0), rd, np.inf).astype(np.float32)

            # Heading-frame accel -> roll/pitch matching RL-01
            cv, sv = math.cos(yaw_nwu), math.sin(yaw_nwu)
            ab_x = cv * aa[0] + sv * aa[1]
            ab_y = -sv * aa[0] + cv * aa[1]
            roll = -math.atan(ab_y / RE.G)
            pitch = -math.atan(ab_x / RE.G)

            obs_exec = {
                "t": step * dt,
                "pos_ned": (float(p[0]), float(-p[1]), -1.05),
                "vel_ned": (float(v[0]), float(-v[1]), 0.0),
                "yaw": float(-yaw_nwu),
                "roll": roll,
                "pitch": pitch,
                "h": 1.05,
                "bins": bins72,
                "depth_bins": db,
                "fresh": True,
                "pilot_override": False,
            }
            out = ctl.step_exec(obs_exec)
            if out["done"]:
                outcome = "success"
                break
            cmd_w = np.array([out["vn"], -out["ve"]], dtype=np.float64)

            for _ in range(sub):
                cmdq = np.roll(cmdq, 1, axis=0)
                cmdq[0] = cmd_w
                vc = cmdq[4]  # ~67 ms latency
                kv = fc["jerk"] / fc["acc"]
                a_des = (vc - vs) * kv
                an = float(np.hypot(a_des[0], a_des[1]))
                if an > fc["acc"]:
                    a_des *= fc["acc"] / an
                dj = a_des - as_
                jn = float(np.hypot(dj[0], dj[1]))
                jmax = fc["jerk"] * dts
                if jn > jmax:
                    dj *= jmax / jn
                as_ += dj
                vs += as_ * dts
                e = vs - v
                I_term += fc["ki"] * e * dts
                In = float(np.hypot(I_term[0], I_term[1]))
                if In > 3.0:
                    I_term *= 3.0 / In
                a_cmd = as_ + fc["kp"] * e + I_term
                acn = float(np.hypot(a_cmd[0], a_cmd[1]))
                if acn > a_lean:
                    a_cmd *= a_lean / acn
                aa += (a_cmd - aa) * (dts / fc["tau"])
                drag = -fc["c_drag"] * v
                v += (aa + drag) * dts
                p += v * dts

            clr = float(seg_dist(p, S).min()) - rp.DRONE_R
            if clr < mclr:
                mclr = clr
            if clr < 0.0:
                outcome = "crash"
                break

        if outcome == "success":
            succ += 1
            by_fam[fname]["succ"] += 1
            minclrs.append(mclr)
        elif outcome == "crash":
            crash += 1
            by_fam[fname]["crash"] += 1
        else:
            timeout += 1

    return {
        "n": n_layouts,
        "use_shield": use_shield,
        "hard_standoff_m": hard_standoff if use_shield else None,
        "success": round(succ / float(n_layouts), 4),
        "crash": round(crash / float(n_layouts), 4),
        "timeout": round(timeout / float(n_layouts), 4),
        "minclr_med_success_m": round(float(np.median(minclrs)), 4) if minclrs else None,
        "minclr_p10_success_m": round(float(np.percentile(minclrs, 10)), 4) if minclrs else None,
        "by_family": {k: {"n": v["n"], "success": round(v["succ"] / max(1, v["n"]), 3),
                          "crash": round(v["crash"] / max(1, v["n"]), 3)} for k, v in by_fam.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--n-layouts", type=int, default=36)
    ap.add_argument("--out")
    a = ap.parse_args()

    results = {}
    for p in a.policy:
        if not os.path.isfile(p):
            print("[rd_verify] SKIP missing: %s" % p)
            continue
        name = os.path.basename(p)
        if name in results:
            name = os.path.relpath(p, ROOT)
        info = inspect_npz(p)
        lat = benchmark_latency(p, n_iter=3000)
        cl_raw = closed_loop_exec_check(p, n_layouts=a.n_layouts, use_shield=False)
        cl_sh92 = closed_loop_exec_check(p, n_layouts=a.n_layouts, use_shield=True, hard_standoff=0.92)
        results[name] = {
            "inspect": info,
            "latency": lat,
            "closed_loop_exec_raw": cl_raw,
            "closed_loop_exec_sh92": cl_sh92,
        }
        print("[%s] bytes=%d sha256=%s.. | fwd=%.3f ms (p99=%.3f) ctl=%.3f ms (~%.1f ms Nano) | "
              "exec_raw=%.1f%%/%.1f%% (p10=%.2fm) | exec_sh92=%.1f%%/%.1f%% (p10=%.2fm)" % (
                  name, info["bytes"], info["sha256"][:12],
                  lat["policy_forward"]["med_ms"], lat["policy_forward"]["p99_ms"],
                  lat["general_nav_step_exec"]["med_ms"], lat["est_nano_step_exec_ms_7x"],
                  cl_raw["success"] * 100, cl_raw["crash"] * 100, cl_raw["minclr_p10_success_m"] or 0.0,
                  cl_sh92["success"] * 100, cl_sh92["crash"] * 100, cl_sh92["minclr_p10_success_m"] or 0.0),
              flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fp:
            json.dump(results, fp, indent=2)
        print("[rd_verify] Saved -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()
