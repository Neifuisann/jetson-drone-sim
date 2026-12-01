#!/usr/bin/env python3
"""Bundle the clamp topology optimisation into one Kaggle kernel script, ready to push.

  python3 real/frame/t810_quad/kaggle/build.py --slug t810-clamp-topo2 -- --vol 6.5 8 9.5 11 --iters 170 --rmin 1.2 --fe32 --tol 1e-5
  kaggle kernels push -p real/frame/t810_quad/kaggle --timeout 10800
  rl/kaggle/wait_pull.sh t810-clamp-topo2 real/frame/t810_quad/results/kaggle/t810-clamp-topo2 180

Runs one topo_gpu.py per GPU in the session (Kaggle's T4 session has two), --vol targets dealt
out round robin; output in run/gpu<i>/. Use --fe32 (float32 FE solve: 9.7 s per iteration on a
T4 against 26 s in float64, same objective to 0.1 %, benchmark 2026-11-26).
Embeds topo_gpu.py and the 0.5 mm problem file (results/topo_problem_0.5.npz, made by
top_clamp.py; ~0.35 MB) as a base64 zip, so the kernel needs only torch + numpy (in Kaggle's
image) and no dataset upload. Runs on Kaggle's default GPU, private, no internet. Output: the
kernel's /kaggle/working/run (topo_<vol>.npz, topo.log, summary.json), pulled with
`kaggle kernels output`.
"""
import argparse, base64, io, json, os, subprocess, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PART = os.path.dirname(HERE)

TEMPLATE = '''# T810 arm clamp topology optimisation, bundled by real/frame/t810_quad/kaggle/build.py (%(commit)s)
# args: %(args)s
import base64, io, os, shutil, subprocess, sys, time, zipfile
BLOB = "%(blob)s"
src = "/kaggle/working/src"
zipfile.ZipFile(io.BytesIO(base64.b64decode(BLOB))).extractall(src)
os.makedirs("/kaggle/working/run", exist_ok=True)
subprocess.run(["nvidia-smi"], check=False)
t0 = time.time()
import torch
argv = %(argv)r
ngpu = max(1, torch.cuda.device_count())
# one process per GPU (Kaggle's T4 session has 2): the --vol targets are dealt out round robin
vols = []
if "--vol" in argv:
    i = argv.index("--vol") + 1
    while i < len(argv) and not argv[i].startswith("--"):
        vols.append(argv.pop(i))
    argv.remove("--vol")
groups = [vols[g::ngpu] for g in range(ngpu)] if vols else [[]]
procs = []
for g, vg in enumerate(groups):
    if vols and not vg:
        continue
    out = "/kaggle/working/run/gpu%%d" %% g
    cmd = [sys.executable, "-u", os.path.join(src, "topo_gpu.py"), os.path.join(src, "problem.npz"),
           "--out", out, "--device", "cuda:%%d" %% g] + argv + (["--vol"] + vg if vg else [])
    print(" ".join(cmd), flush=True)
    procs.append(subprocess.Popen(cmd))
rc = [p.wait() for p in procs]
print("topo_gpu.py exit %%s after %%.2f h" %% (rc, (time.time() - t0) / 3600), flush=True)
shutil.rmtree(src, ignore_errors=True)
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--slug', required=True)
    ap.add_argument('--user', default='neifuisan')
    ap.add_argument('--problem', default=os.path.join(PART, 'results', 'topo_problem_0.5.npz'))
    ap.add_argument('args', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    argv = [x for x in a.args if x != '--']
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(PART, 'topo_gpu.py'), 'topo_gpu.py')
        z.write(a.problem, 'problem.npz')
    blob = base64.b64encode(buf.getvalue()).decode()
    try:
        commit = subprocess.check_output(['git', '-C', PART, 'rev-parse', '--short', 'HEAD'], text=True).strip()
        if subprocess.run(['git', '-C', PART, 'diff', '--quiet', 'HEAD', '--', '.']).returncode != 0:
            commit += '+dirty'
    except Exception:
        commit = '?'
    with open(os.path.join(HERE, 'topo_kernel.py'), 'w') as f:
        f.write(TEMPLATE % dict(commit=commit, args=' '.join(argv), blob=blob, argv=argv))
    meta = dict(id=f'{a.user}/{a.slug}', title=a.slug, code_file='topo_kernel.py', language='python',
                kernel_type='script', is_private='true', enable_gpu='true', enable_tpu='false',
                enable_internet='false', dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])
    json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
    print(f'{HERE} ({len(blob) // 1024} kB): kaggle kernels push -p {HERE}')


if __name__ == '__main__':
    main()
