#!/usr/bin/env python3
"""Search PX4 gains for the Kakute drone in the sim: cross-entropy method over gain multipliers.

  python3 scripts/kakute_param_opt.py <stage> <out_dir> [--model gz_t810_loaded_quad] [--gens 5]
      [--pop 6] [--par 3] [--confirm 2]
  stage: rate  (MC_ROLLRATE/PITCHRATE_P/I/D, MC_ROLL_P/PITCH_P; yaw fixed; flight rate_step_test.py, score px4_rate_track.py)
         z     (MPC_Z_VEL_P_ACC, MPC_Z_VEL_I_ACC, MPC_Z_P; flight kakute_weight_test.py,
               score px4_weight_response.py)

Why: on 2026-12-01 the drone flew fully loaded (~3.1 kg, sess144) on gains tuned for ~2.4 kg. The
sim model t810_loaded_quad was fitted to that log (real/laptop/px4_sysid.py), so gains can be
searched in the sim before a flight. A hand A/B (sim/kakute_cases_*.txt) tries a few points; this
walks the space itself.

Method: each candidate is a vector of log-multipliers on the FC's current gains (BASE below, the
values flown since 2026-11-29). Generation 0 has the FC gains twice (run-to-run spread, motor-noise
reference) plus samples around them; every later generation has the current mean plus samples from
N(mean, std). The best `elite` (half the population) set the next mean and std (std is floored at
0.05 so the search does not freeze on sim noise). Multipliers are clipped to [0.4, 2.5]. Each
generation is one scripts/sim_batch.sh call (one sim per instance, `--par` at a time; never start
a second sim_batch.sh while this runs). At the end the best candidate and the FC gains fly
`--confirm` more times each. Everything is in <out_dir>/opt.json; <out_dir>/g<k>/ has the logs.

Costs (lower is better; sim-only terms, the sim has no frame resonance or FFT notch, so a motor
noise guard keeps D and P from running away):
  rate: per roll/pitch: err (rms rate error / rms setpoint) + rise/1000 (tilt rise to 90 %, ms)
        + max(0, overshoot - 10 %)/50 + ring/5 (deg); yaw is left out (fixed gains, see STAGES);
        + 3 x max(0, hover motor noise / FC-gain noise - 1.3)
  z:    mean over the weight steps of |sag| (m) + 0.05 x back (s) + over (m) + 2 x z rms (m)
        + 20 x max(0, thrust jitter - 1.3 x FC-gain jitter)
A run that does not fly the whole profile and land costs 10.
"""
import argparse
import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real/laptop"))

# FC values flown since 2026-11-29 (kakuteh7_px4_t810_frame + xy_hold + z_hold); fixed in every run
FIXED = dict(EKF2_TERR_NOISE=0.5, MPC_JERK_MAX=8, MPC_XY_VEL_P_ACC=2.4, MPC_XY_P=0.8)
STAGES = {
    "rate": dict(
        flight="rate_step_test.py", topics="sim/kakute_logger_topics_rate.txt",
        base=dict(MC_ROLLRATE_P=0.18, MC_ROLLRATE_I=0.24, MC_ROLLRATE_D=0.0036,
                  MC_PITCHRATE_P=0.18, MC_PITCHRATE_I=0.24, MC_PITCHRATE_D=0.0036,
                  MC_YAWRATE_P=0.30, MC_YAWRATE_I=0.15, MC_ROLL_P=7.0, MC_PITCH_P=7.0,
                  MPC_Z_VEL_P_ACC=4.0, MPC_Z_VEL_I_ACC=3.0, MPC_Z_P=1.5),
        # knob -> params it scales together (roll and pitch share: same frame, near-equal inertia fit)
        knobs={"rp_P": ["MC_ROLLRATE_P", "MC_PITCHRATE_P"], "rp_I": ["MC_ROLLRATE_I", "MC_PITCHRATE_I"],
               "rp_D": ["MC_ROLLRATE_D", "MC_PITCHRATE_D"], "att_P": ["MC_ROLL_P", "MC_PITCH_P"]}),
        # yaw gains are not searched: the loaded model's yaw is slower than the real drone's (178 vs
        # 86 ms lag; Gazebo has no prop spin-up torque), so a yaw optimum here would be wrong there
    "z": dict(
        flight="kakute_weight_test.py", topics="sim/kakute_logger_topics.txt",
        base=dict(MC_ROLLRATE_P=0.18, MC_ROLLRATE_I=0.24, MC_ROLLRATE_D=0.0036,
                  MC_PITCHRATE_P=0.18, MC_PITCHRATE_I=0.24, MC_PITCHRATE_D=0.0036,
                  MC_YAWRATE_P=0.30, MC_YAWRATE_I=0.15,
                  MPC_Z_VEL_P_ACC=4.0, MPC_Z_VEL_I_ACC=3.0, MPC_Z_P=1.5),
        knobs={"zv_P": ["MPC_Z_VEL_P_ACC"], "zv_I": ["MPC_Z_VEL_I_ACC"], "z_P": ["MPC_Z_P"]}),
}


def params_for(stage, x, base_override):
    st = STAGES[stage]
    p = dict(FIXED)
    p.update(st["base"])
    p.update(base_override)
    for k, v in zip(st["knobs"], x):
        for name in st["knobs"][k]:
            p[name] = p[name] * math.exp(v)
    return p


def fmt(v):
    return ("%.5g" % v) if isinstance(v, float) else str(v)


def run_gen(stage, outdir, names, cands, model, par):
    outdir.mkdir(parents=True, exist_ok=True)
    cases = outdir / "cases.txt"
    with open(cases, "w") as f:
        for n, p in zip(names, cands):
            f.write("%s indoor_1k %s\n" % (n, " ".join("%s=%s" % (k, fmt(v)) for k, v in p.items())))
    env = dict(os.environ, SIM_BATCH_AUTOSTART="4052", SIM_BATCH_MODEL=model,
               SIM_BATCH_FLIGHT=STAGES[stage]["flight"], SIM_BATCH_TOPICS=str(ROOT / STAGES[stage]["topics"]))
    with open(outdir / "batch.log", "w") as log:
        subprocess.run([str(ROOT / "scripts/sim_batch.sh"), str(outdir), str(cases), str(par)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    blog = (outdir / "batch.log").read_text()
    return {n: ("%s (instance" % n in blog and "PASS" in blog.split("%s (instance" % n, 1)[1].split("\n", 1)[0])
            for n in names}


def metrics(stage, ulg):
    if stage == "rate":
        import px4_rate_track as rt
        r = rt.analyse(str(ulg))
        m = {}
        for ax in ("roll", "pitch", "yaw"):
            for k in ("lag", "gain", "err", "rise", "over", "ring"):
                m["%s_%s" % (ax, k)] = float(r[ax][k])
        m["noise"] = float(r["hover"]["motor_noise"])
        return m
    import px4_weight_response as wr
    r = wr.score(str(ulg))
    ev = r["ev"]
    m = dict(n=len(ev), thr_std=float(r["thr_std"]))
    for k in ("sag", "back", "over", "zrms"):
        vals = [abs(e[k]) for e in ev if e[k] is not None and np.isfinite(e[k])]
        m[k] = float(np.mean(vals)) if vals else float("nan")
    return m


def cost(stage, m, ref):
    if m is None:
        return 10.0
    if stage == "rate":
        c = 0.0
        for ax, w in (("roll", 1.0), ("pitch", 1.0)):  # yaw: not searched, model not trusted
            rise = m[ax + "_rise"] if np.isfinite(m[ax + "_rise"]) else 600.0
            c += w * (m[ax + "_err"] + rise / 1000 + max(0.0, m[ax + "_over"] - 10) / 50 + m[ax + "_ring"] / 5)
        if ref.get("noise"):
            c += 3 * max(0.0, m["noise"] / ref["noise"] - 1.3)
        return float(c)
    if m["n"] < 2 or not np.isfinite(m["sag"]):
        return 10.0
    c = m["sag"] + 0.05 * m["back"] + m["over"] + 2 * m["zrms"]
    if ref.get("thr_std"):
        c += 20 * max(0.0, m["thr_std"] - 1.3 * ref["thr_std"])
    return float(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("out")
    ap.add_argument("--model", default="gz_t810_loaded_quad")
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--pop", type=int, default=6)
    ap.add_argument("--par", type=int, default=3)
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--std", type=float, default=0.3, help="initial std of the log-multipliers")
    ap.add_argument("--base", nargs="*", default=[], help="PARAM=value overrides of the starting gains")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base_override = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.base}
    knobs = list(STAGES[a.stage]["knobs"])
    D = len(knobs)
    rng = np.random.default_rng(1)
    mean, std = np.zeros(D), np.full(D, a.std)
    lo, hi = math.log(0.4), math.log(2.5)
    hist, ref = [], {}
    state = out / "opt.json"

    def save():
        json.dump(dict(stage=a.stage, knobs=knobs, model=a.model, ref=ref, hist=hist,
                       mean=mean.tolist(), std=std.tolist()), open(state, "w"), indent=1)

    for g in range(a.gens):
        xs = [mean.copy()]
        if g == 0:
            xs.append(np.zeros(D))  # FC gains twice: spread + reference
        while len(xs) < a.pop:
            xs.append(np.clip(mean + std * rng.standard_normal(D), lo, hi))
        names = ["g%d_%d" % (g, i) for i in range(len(xs))]
        ok = run_gen(a.stage, out / ("g%d" % g), names, [params_for(a.stage, x, base_override) for x in xs],
                     a.model, a.par)
        ms = []
        for n in names:
            ulg = out / ("g%d" % g) / (n + ".ulg")
            try:
                ms.append(metrics(a.stage, ulg) if ok[n] and ulg.exists() else None)
            except Exception as e:  # a scorer crash is a failed run, not a dead search
                print("score failed %s: %s" % (n, e))
                ms.append(None)
        if g == 0:
            fc = [m for m in ms[:2] if m]
            if fc:
                key = "noise" if a.stage == "rate" else "thr_std"
                ref[key] = float(np.mean([m[key] for m in fc]))
        for n, x, m in zip(names, xs, ms):
            hist.append(dict(name=n, gen=g, x=x.tolist(), mult=np.exp(x).round(3).tolist(), m=m,
                             cost=cost(a.stage, m, ref)))
        cur = [h for h in hist if h["gen"] == g]
        cur.sort(key=lambda h: h["cost"])
        print("gen %d (mean mult %s, std %s)" % (g, np.exp(mean).round(2).tolist(), std.round(2).tolist()))
        for h in cur:
            print("  %-7s cost %.3f  mult %s" % (h["name"], h["cost"], dict(zip(knobs, h["mult"]))))
        elite = [np.array(h["x"]) for h in cur[: max(2, a.pop // 2)] if h["cost"] < 10]
        best_all = min(hist, key=lambda h: h["cost"])
        if best_all["gen"] != g:
            elite.append(np.array(best_all["x"]))
        if elite:
            E = np.array(elite)
            mean = E.mean(0)
            std = np.maximum(0.05, 0.7 * E.std(0) + 0.3 * std)
        save()
        sys.stdout.flush()

    best = min(hist, key=lambda h: h["cost"])
    print("best %s cost %.3f mult %s" % (best["name"], best["cost"], dict(zip(knobs, best["mult"]))))
    if a.confirm:
        xb = np.array(best["x"])
        xs = [xb] * a.confirm + [np.zeros(D)] * a.confirm
        names = ["best_%d" % i for i in range(a.confirm)] + ["fc_%d" % i for i in range(a.confirm)]
        ok = run_gen(a.stage, out / "confirm", names, [params_for(a.stage, x, base_override) for x in xs],
                     a.model, a.par)
        for n, x in zip(names, xs):
            ulg = out / "confirm" / (n + ".ulg")
            try:
                m = metrics(a.stage, ulg) if ok[n] and ulg.exists() else None
            except Exception:
                m = None
            hist.append(dict(name=n, gen="confirm", x=x.tolist(), mult=np.exp(x).round(3).tolist(), m=m,
                             cost=cost(a.stage, m, ref)))
            print("  %-7s cost %.3f" % (n, hist[-1]["cost"]))
    bp = params_for(a.stage, np.array(best["x"]), base_override)
    print("best params:", " ".join("%s=%s" % (k, fmt(bp[k])) for k in sorted(bp) if k not in FIXED))
    save()


if __name__ == "__main__":
    main()
