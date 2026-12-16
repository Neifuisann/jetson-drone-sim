#!/usr/bin/env python3
"""Run GPU workloads on Google Colab Pro/Ultra via colab-cli (`~/.local/bin/colab`),
pulling results back and ALWAYS stopping the runtime in `finally:` + signal trap
so compute units never leak.

Supports all `rl/` GPU workloads:
  - `train.py` (default, legacy compatible)
  - `colab_sysid.py` (Dec 14-15 Kakute H7 system identification)
  - `colab_mc_opt.py` (10k-world vectorized CUDA Monte Carlo + CMA-ES RTH/Mission opt)
  - `colab_general_nav.py` (general-purpose PX4 v1.18 obstacle + waypoint + RTH RL nav)
  - `colab_pad_stress.py` (GPU synthetic glare/blur/shadow/occlusion A3 pad stress-test)

Usage:
  # Probe balance, active sessions, and GPU allocation (H100 -> A100 -> L4 -> T4):
  python3 rl/colab_run.py --check --gpu auto

  # Run a GPU workload (auto-picks strongest available GPU, or specify --gpu H100|A100|L4|G4|T4):
  python3 rl/colab_run.py --gpu auto --script colab_mc_opt.py --out /tmp/colab_mc \\
    -- --n-worlds 10240 --generations 80

  # Run with extra local data files uploaded to /content/rl_work/data/<basename>:
  python3 rl/colab_run.py --gpu A100 --script colab_pad_stress.py \\
    --data sim/rth/pad_A3.png --data real/jetson/belly_calib.json --data real/jetson/pad.py \\
    --out /tmp/colab_pad -- --n-frames 12000

Defaults and why:
  --gpu auto          prefers H100 -> A100 -> L4 -> T4; explicit values are strictly validated
                      against {T4, L4, G4, A100, H100} so typos can never silently allocate A100
  --session <prefix>  always named with `-s <name>` and torn down in finally + SIGINT/SIGTERM
"""
import argparse
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
COLAB = os.path.expanduser("~/.local/bin/colab")
VALID_GPUS = ("T4", "L4", "G4", "A100", "H100")
GPU_PREF = ("H100", "A100", "L4", "T4")

BASE_FILES = [
    "train.py",
    "export.py",
    "rlnav/__init__.py",
    "rlnav/layouts.py",
    "rlnav/general_layouts.py",
    "rlnav/env.py",
    "rlnav/ppo.py",
    "rlnav/evaluate.py",
    "colab_sysid.py",
    "colab_mc_opt.py",
    "colab_general_nav.py",
    "colab_pad_stress.py",
    "sysid_kakute_h7_20261215.json",
]


def parse_balance(text):
    m = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", text or "")
    return float(m.group(1)) if m else None


def get_usage():
    r = subprocess.run([COLAB, "usage"], capture_output=True, text=True, check=False)
    out = (r.stdout or "") + (r.stderr or "")
    return parse_balance(out), out.strip()


def stop_session(sid):
    print("[colab_run] Stopping Colab session %s..." % sid, flush=True)
    subprocess.run([COLAB, "stop", "-s", sid], check=False)


def verify_zero_sessions():
    r = subprocess.run([COLAB, "sessions"], capture_output=True, text=True, check=False)
    out = (r.stdout or "").strip()
    print("[colab_run] Active sessions check:\n%s" % out, flush=True)
    return "No active sessions" in out


def run_cmd(cmd, check=True, timeout=None, input_text=None):
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, timeout=timeout, input=input_text)


def try_allocate(sid, gpu, high_mem=False, env=None):
    cmd = [COLAB, "new", "-s", sid, "--gpu", gpu]
    if high_mem:
        cmd.append("--high-mem")
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def make_py_exec(shell_cmd):
    """Wrap a bash command for `colab exec` (which executes Python in the remote Jupyter kernel)."""
    return (
        "import subprocess, sys\n"
        "cmd = %r\n"
        "p = subprocess.Popen(['bash', '-lc', cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "for line in p.stdout:\n"
        "    print(line, end='', flush=True)\n"
        "rc = p.wait()\n"
        "if rc != 0:\n"
        "    raise SystemExit(rc)\n"
    ) % (shell_cmd,)


def check_colab(gpu="auto", fast=False, high_mem=False):
    bal0, utxt = get_usage()
    print(utxt, flush=True)
    verify_zero_sessions()
    tiers = list(GPU_PREF) if gpu == "auto" else [gpu]
    env = dict(os.environ)
    if fast:
        env["COLAB_CLI_ASSIGN_RETRIES"] = "1"
        env["COLAB_CLI_RETRY_BACKOFF"] = "5"
    results = {}
    for g in tiers:
        sid = "probe-%s-%d" % (g.lower(), int(time.time()))
        t0 = time.time()
        allocated = False
        try:
            r = try_allocate(sid, g, high_mem=(high_mem or g in ("A100", "H100")), env=env)
            dt = time.time() - t0
            comb = (r.stdout or "") + "\n" + (r.stderr or "")
            if r.returncode == 0:
                allocated = True
                info = subprocess.run(
                    [COLAB, "exec", "-s", sid, "--timeout", "120"],
                    input=make_py_exec("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
                    capture_output=True, text=True, check=False,
                )
                gpu_info = " | ".join(l for l in (info.stdout or "").splitlines() if l.strip() and not l.startswith("[colab]"))
                results[g] = "OK (%.1fs): %s" % (dt, gpu_info)
                print("[probe] %s: %s" % (g, results[g]), flush=True)
            else:
                reason = "HTTP 503 Service Unavailable" if "503" in comb or "Service Unavailable" in comb else comb.strip().splitlines()[-1]
                results[g] = "FAIL rc=%d (%.1fs): %s" % (r.returncode, dt, reason)
                print("[probe] %s: %s" % (g, results[g]), flush=True)
        finally:
            if allocated:
                stop_session(sid)
    bal1, _ = get_usage()
    verify_zero_sessions()
    if bal0 is not None and bal1 is not None:
        print("[probe] Balance: %.2f -> %.2f CU (delta %.2f CU)" % (bal0, bal1, bal0 - bal1), flush=True)
    ok_tiers = [g for g, msg in results.items() if msg.startswith("OK")]
    return 0 if ok_tiers else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="probe Colab runtime allocation and immediately release")
    ap.add_argument("--fast-check", action="store_true", help="with --check, use 1 retry instead of 3")
    ap.add_argument("--gpu", default="auto", help="auto (H100->A100->L4->T4) | T4 | L4 | G4 | A100 | H100")
    ap.add_argument("--high-mem", action="store_true", help="request high-RAM shape (always enabled for A100/H100)")
    ap.add_argument("--script", default="train.py", help="script inside rl/ to execute remotely")
    ap.add_argument("--session", default="rl-gpu-%d" % int(time.time()))
    ap.add_argument("--out", help="local output directory")
    ap.add_argument("--resume", help="optional local ckpt.pt to upload as /content/rl_work/src/ckpt_in.pt")
    ap.add_argument("--data", action="append", default=[],
                    help="extra local file(s) uploaded to /content/rl_work/data/<basename>")
    ap.add_argument("--pip", action="append", default=[],
                    help="optional pip packages to install on the VM before running")
    ap.add_argument("script_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()

    if a.gpu != "auto" and a.gpu not in VALID_GPUS:
        ap.error("--gpu must be 'auto' or one of %s (got %r)" % (VALID_GPUS, a.gpu))
    if a.check:
        sys.exit(check_colab(a.gpu, fast=a.fast_check, high_mem=a.high_mem))
    if not a.out:
        ap.error("--out is required unless --check is passed")

    script_path = os.path.join(HERE, a.script)
    if not os.path.isfile(script_path):
        ap.error("Script not found in rl/: %s" % a.script)

    argv = [x for x in a.script_args if x != "--"]
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="colab_rl_")
    bundle = os.path.join(tmp, "rl_bundle.tar.gz")
    with tarfile.open(bundle, "w:gz") as tf:
        added = set()
        for f in BASE_FILES + [a.script]:
            full = os.path.join(HERE, f)
            if os.path.isfile(full) and f not in added:
                tf.add(full, arcname="src/" + f)
                added.add(f)
        if a.resume:
            tf.add(a.resume, arcname="src/ckpt_in.pt")
        for dp in a.data:
            if not os.path.exists(dp):
                ap.error("--data path not found: %s" % dp)
            tf.add(dp, arcname="data/" + os.path.basename(dp))
    if a.resume and a.script == "train.py":
        argv += ["--resume", "/content/rl_work/src/ckpt_in.pt"]

    bal0, _ = get_usage()
    started_sid = None
    chosen_gpu = None

    def _on_signal(signum, _frame):
        if started_sid:
            stop_session(started_sid)
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        tiers = list(GPU_PREF) if a.gpu == "auto" else [a.gpu]
        last_err = ""
        for g in tiers:
            sid = "%s-%s" % (a.session, g.lower()) if a.gpu == "auto" else a.session
            hm = a.high_mem or (g in ("A100", "H100"))
            print("[colab_run] Trying GPU %s%s (session %s)..." % (g, " (high-mem)" if hm else "", sid), flush=True)
            r = try_allocate(sid, g, high_mem=hm)
            if r.returncode == 0:
                started_sid = sid
                chosen_gpu = g
                print("[colab_run] Allocated %s on session %s" % (g, sid), flush=True)
                break
            last_err = (r.stdout or "") + "\n" + (r.stderr or "")
            print("[colab_run] %s unavailable (rc=%d)" % (g, r.returncode), flush=True)
        if not started_sid:
            sys.stderr.write(last_err + "\n")
            raise RuntimeError("Could not allocate any GPU from %s" % (tiers,))

        run_cmd([COLAB, "upload", "-s", started_sid, bundle, "/content/rl_bundle.tar.gz"])
        pip_cmd = ""
        if a.pip:
            pip_cmd = "pip install -q " + " ".join(shlex.quote(p) for p in a.pip) + " && "
        quoted_args = " ".join(shlex.quote(x) for x in argv)
        remote_cmd = (
            "set -o pipefail && "
            "mkdir -p /content/rl_work/src /content/rl_work/data /content/rl_work/run && "
            "tar -xzf /content/rl_bundle.tar.gz -C /content/rl_work && "
            "nvidia-smi && "
            "%s"
            "python3 -u /content/rl_work/src/%s --out /content/rl_work/run %s "
            "2>&1 | tee /content/rl_work/run/run.log && "
            "tar -czf /content/rl_out.tar.gz -C /content/rl_work/run ."
        ) % (pip_cmd, shlex.quote(a.script), quoted_args)
        run_cmd([COLAB, "exec", "-s", started_sid, "--timeout", "0"], input_text=make_py_exec(remote_cmd))
        out_tar = os.path.join(tmp, "rl_out.tar.gz")
        run_cmd([COLAB, "download", "-s", started_sid, "/content/rl_out.tar.gz", out_tar])
        with tarfile.open(out_tar, "r:gz") as tf:
            tf.extractall(a.out)
        print("[colab_run] Downloaded %s (%s) output to %s" % (a.script, chosen_gpu, a.out), flush=True)
    finally:
        if started_sid:
            stop_session(started_sid)
        shutil.rmtree(tmp, ignore_errors=True)
        bal1, _ = get_usage()
        verify_zero_sessions()
        if bal0 is not None and bal1 is not None:
            print("[colab_run] Compute units: %.2f -> %.2f (used %.2f CU on %s)" % (
                bal0, bal1, bal0 - bal1, chosen_gpu or "none"), flush=True)


if __name__ == "__main__":
    main()
