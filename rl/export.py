#!/usr/bin/env python3
"""Checkpoint -> policy.npz for real/jetson/rl_policy_np.Policy, and a check that the numpy
forward pass equals torch's on random observations.

  PYTHONPATH=rl/.torch python3 rl/export.py rl/runs/<date>/<run>/run/ckpt.pt [--out policy.npz]
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "real", "jetson"))
import rl_policy_np as rp  # noqa: E402
from rlnav.ppo import ActorCritic, RunningNorm, export_npz  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--out")
    ap.add_argument("--meta", default="")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu")
    out = a.out or os.path.join(os.path.dirname(a.ckpt), "policy.npz")
    meta = a.meta or "%s %.0fM steps" % (os.path.basename(os.path.dirname(os.path.abspath(a.ckpt))), ck.get("steps", 0) / 1e6)
    export_npz(ck, out, meta)
    ac = ActorCritic(rp.OBS_DIM, 2, tuple(ck["hidden"]))
    ac.load_state_dict(ck["ac"])
    nm = RunningNorm(rp.OBS_DIM, "cpu")
    nm.mean, nm.var = ck["norm_mean"], ck["norm_var"]
    pol = rp.Policy(out)
    x = torch.rand(256, rp.OBS_DIM) * 2 - 1
    with torch.no_grad():
        ref = ac.pi(nm(x)).clamp(-1, 1).numpy()
    got = np.stack([pol(xi) for xi in x.numpy()])
    err = float(np.abs(ref - got).max())
    print("%s (%s): max |numpy - torch| = %.2e over 256 random observations" % (out, meta, err))
    assert err < 1e-4


if __name__ == "__main__":
    main()
