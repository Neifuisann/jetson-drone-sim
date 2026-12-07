#!/usr/bin/env python3
"""Bundle rl/ into one Kaggle kernel script and its metadata, ready for `kaggle kernels push`.

  python3 rl/kaggle/build.py --slug rl-nav-full1 -- --steps 3e8 --n-envs 2048
  kaggle kernels push -p rl/kaggle
  kaggle kernels status <user>/rl-nav-full1
  kaggle kernels output <user>/rl-nav-full1 -p rl/runs/<date>/rl-nav-full1

  --resume <local ckpt.pt> bundles that checkpoint (~0.7 MB) and continues from its step count
  (train.py's --steps is the total, so pass more than the checkpoint has).

Why one script and no dataset: the sim is ~60 kB of Python; embedding it (zip, base64) in the
kernel keeps the code that ran in the kernel's own version history and needs no second upload.
The kernel unpacks to /kaggle/working/src, runs rl/train.py with the arguments after "--",
writes the run to /kaggle/working/run (pulled by `kaggle kernels output`), and deletes src.
Private, GPU on (Kaggle's default GPU, a T4 in 2026-11), no internet needed (torch, numpy,
matplotlib are in Kaggle's image).
"""
import argparse
import base64
import io
import json
import os
import subprocess
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.dirname(HERE)
ROOT = os.path.dirname(RL)
FILES = ["train.py", "export.py", "rlnav/__init__.py", "rlnav/layouts.py", "rlnav/env.py", "rlnav/ppo.py", "rlnav/evaluate.py"]

TEMPLATE = '''# rl/ navigation policy training, bundled by rl/kaggle/build.py from commit %(commit)s
# args: %(args)s
import base64, io, os, shutil, subprocess, sys, time, zipfile
import glob as _glob
BLOB = "%(blob)s"
RESUME_REL = %(resume_rel)r
src = "/kaggle/working/src"
zipfile.ZipFile(io.BytesIO(base64.b64decode(BLOB))).extractall(src)
os.makedirs("/kaggle/working/run", exist_ok=True)
subprocess.run(["nvidia-smi"], check=False)
t0 = time.time()
cmd = [sys.executable, "-u", os.path.join(src, "train.py"), "--out", "/kaggle/working/run"] + %(argv)r
if RESUME_REL:
    cands = sorted(_glob.glob("/kaggle/input/**/" + os.path.basename(RESUME_REL), recursive=True))
    print("kaggle input resume candidates:", cands, flush=True)
    hit = [p for p in cands if p.endswith("/" + RESUME_REL.lstrip("/"))] or cands
    if not hit:
        raise FileNotFoundError("Could not find %%s under /kaggle/input" %% RESUME_REL)
    cmd += ["--resume", hit[0]]
print(" ".join(cmd), flush=True)
with open("/kaggle/working/run/train.log", "w") as log:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    rc = p.wait()
print("train.py exit %%d after %%.2f h" %% (rc, (time.time() - t0) / 3600), flush=True)
shutil.rmtree(src, ignore_errors=True)
if rc:
    sys.exit(rc)
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--user", default="neifuisan")
    ap.add_argument("--gpu", default="true")
    ap.add_argument("--resume", help="local ckpt.pt to bundle (or relative path inside --kernel-source)")
    ap.add_argument("--kernel-source", help="Kaggle kernel ref (<user>/<slug>) mounted in /kaggle/input")
    ap.add_argument("train_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    argv = [x for x in a.train_args if x != "--"]
    resume_rel = None
    if a.resume and a.kernel_source:
        resume_rel = a.resume
    elif a.resume:
        argv += ["--resume", "/kaggle/working/src/ckpt_in.pt"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(os.path.join(RL, f), f)
        if a.resume and not a.kernel_source:
            z.write(a.resume, "ckpt_in.pt")
    blob = base64.b64encode(buf.getvalue()).decode()
    try:
        commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "HEAD", "--", "rl"]).returncode != 0
        commit += "+dirty" if dirty else ""
    except Exception:
        commit = "?"
    out = HERE  # rl/kaggle: kernel-metadata.json + train_kernel.py (generated, git-ignored)
    with open(os.path.join(out, "train_kernel.py"), "w") as f:
        f.write(TEMPLATE % {"commit": commit, "args": " ".join(argv), "blob": blob, "argv": argv, "resume_rel": resume_rel})
    meta = {"id": "%s/%s" % (a.user, a.slug), "title": a.slug, "code_file": "train_kernel.py",
            "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": a.gpu,
            "enable_tpu": "false", "enable_internet": "false", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [a.kernel_source] if a.kernel_source else [], "model_sources": []}
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
    print("%s (%d kB): kaggle kernels push -p %s" % (out, len(blob) // 1024, out))


if __name__ == "__main__":
    main()
