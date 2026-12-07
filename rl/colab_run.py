#!/usr/bin/env python3
"""Run rl/train.py on a Google Colab Pro/Ultra GPU via colab-cli (`~/.local/bin/colab`),
pulling results back and ALWAYS stopping the runtime in `finally:` so compute units never leak.

Usage (once Colab's `/tun/m/assign` 503 clears):
  python3 rl/colab_run.py --gpu L4 --out rl/runs/2026-12-05/colab-px4 \\
    --resume rl/runs/2026-11-23/rl-nav-t2/run/ckpt.pt \\
    -- --steps 4e8 --n-envs 16384 --horizon 32 --minibatches 8 --fc-preset mixed --est-bias 0.9 --drift-hi 0.06 --eval-every 5e7

Check Colab server status first without spending compute units:
  python3 rl/colab_run.py --check
"""
import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
COLAB = os.path.expanduser("~/.local/bin/colab")
FILES = ["train.py", "export.py", "rlnav/__init__.py", "rlnav/layouts.py", "rlnav/env.py", "rlnav/ppo.py", "rlnav/evaluate.py"]


def run_cmd(cmd, check=True):
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True)


def check_colab(gpu="T4"):
    subprocess.run([COLAB, "usage"], check=False)
    sid = "probe-%d" % int(time.time())
    r = subprocess.run([COLAB, "new", "-s", sid, "--gpu", gpu], capture_output=True, text=True)
    if r.returncode == 0:
        print("Colab %s allocation OK; stopping probe session %s" % (gpu, sid))
        subprocess.run([COLAB, "stop", "-s", sid], check=False)
        return 0
    sys.stderr.write(r.stdout + r.stderr)
    if "503" in (r.stdout + r.stderr):
        sys.stderr.write("\nColab server returned HTTP 503 on /tun/m/assign (Google-side runtime assignment block/outage).\n"
                         "Use `rl/kaggle/build.py` + `kaggle kernels push` while Colab 503 persists.\n")
    return r.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="probe Colab runtime allocation and immediately release")
    ap.add_argument("--gpu", default="L4", help="T4 | L4 | A100")
    ap.add_argument("--session", default="rl-nav-%d" % int(time.time()))
    ap.add_argument("--out", help="local output directory")
    ap.add_argument("--resume", help="optional local ckpt.pt to upload")
    ap.add_argument("train_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.check:
        sys.exit(check_colab(a.gpu))
    if not a.out:
        ap.error("--out is required unless --check is passed")
    argv = [x for x in a.train_args if x != "--"]
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="colab_rl_")
    bundle = os.path.join(tmp, "rl_bundle.tar.gz")
    with tarfile.open(bundle, "w:gz") as tf:
        for f in FILES:
            tf.add(os.path.join(HERE, f), arcname=f)
        if a.resume:
            tf.add(a.resume, arcname="ckpt_in.pt")
    if a.resume:
        argv += ["--resume", "/content/rl_work/src/ckpt_in.pt"]

    started = False
    try:
        run_cmd([COLAB, "new", "-s", a.session, "--gpu", a.gpu])
        started = True
        run_cmd([COLAB, "upload", "-s", a.session, bundle, "/content/rl_bundle.tar.gz"])
        remote_cmd = (
            "mkdir -p /content/rl_work/src /content/rl_work/run && "
            "tar -xzf /content/rl_bundle.tar.gz -C /content/rl_work/src && "
            "nvidia-smi && "
            "python3 -u /content/rl_work/src/train.py --out /content/rl_work/run %s 2>&1 | tee /content/rl_work/run/train.log && "
            "tar -czf /content/rl_out.tar.gz -C /content/rl_work/run ."
        ) % " ".join(argv)
        run_cmd([COLAB, "exec", "-s", a.session, remote_cmd])
        out_tar = os.path.join(tmp, "rl_out.tar.gz")
        run_cmd([COLAB, "download", "-s", a.session, "/content/rl_out.tar.gz", out_tar])
        with tarfile.open(out_tar, "r:gz") as tf:
            tf.extractall(a.out)
        print("Downloaded Colab run to %s" % a.out)
    finally:
        if started:
            print("Stopping Colab session %s so compute units do not leak..." % a.session, flush=True)
            subprocess.run([COLAB, "stop", "-s", a.session], check=False)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
