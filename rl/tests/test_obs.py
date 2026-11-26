#!/usr/bin/env python3
"""The training observation (rl/rlnav/env.py, torch) must equal the deployed one
(real/jetson/rl_policy_np.py, numpy) for the same state, and the numpy sensor reductions must
put things in the right bins.   PYTHONPATH=rl/.torch python3 rl/tests/test_obs.py
"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "rl"))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
import rl_policy_np as rp  # noqa: E402
from rlnav import env as E  # noqa: E402
from rlnav import layouts as LY  # noqa: E402


def test_constants():
    assert rp.OBS_DIM == E.OBS_DIM and rp.N_DEPTH == E.N_DEPTH and rp.N_LIDAR == E.N_LIDAR
    assert rp.DEPTH_MAX == E.DEPTH_MAX and rp.LIDAR_MAX == E.LIDAR_MAX and rp.DEPTH_HALF == E.DEPTH_HALF
    # bin centres: torch rays averaged per bin == numpy bin centres
    tc = E.NavEnv.__new__(E.NavEnv)
    j = np.arange(E.DEPTH_RAYS * E.N_DEPTH)
    off = np.radians(E.DEPTH_HALF - (j + 0.5) * (2 * E.DEPTH_HALF / (E.DEPTH_RAYS * E.N_DEPTH)))
    assert np.allclose(off.reshape(E.N_DEPTH, -1).mean(1), rp.DEPTH_AZ, atol=1e-6)
    j = np.arange(E.LIDAR_RAYS * E.N_LIDAR)
    off = np.radians(-180.0 + (j + 0.5) * (360.0 / (E.LIDAR_RAYS * E.N_LIDAR)))
    assert np.allclose(off.reshape(E.N_LIDAR, -1).mean(1), rp.LIDAR_AZ, atol=1e-6)


def test_obs_equal():
    pool = LY.pool(40, 7)
    cfg = E.Cfg(n=40, hole_hi=0.0, speck_hi=0.0)
    env = E.NavEnv(pool, cfg, seed=3)
    env.yaw_obs_err[:] = 0.0
    for _ in range(25):
        env.step(torch.rand(40, 2) * 2 - 1)
    torch.manual_seed(0)
    depth = env._depth()
    o_t = env.obs(depth).numpy()
    for i in range(40):
        gi = min(int(env.gi[i]), int(env.ngoal[i]) - 1)
        g1 = tuple(env.goals[i, gi, :6].tolist())
        g2 = tuple(env.goals[i, gi + 1, :6].tolist()) if gi + 1 < int(env.ngoal[i]) else None
        ab = env.aa[i].numpy()
        y = float(env.yaw[i])
        abh = rp.rot2(-y).dot(ab)
        roll, pitch = -math.atan(abh[1] / E.G), -math.atan(abh[0] / E.G)
        lb = env.lidar_bins[i].numpy() if bool(env.lidar_on[i]) else None
        o_n = rp.build_obs(env.pe[i].numpy(), env.v[i].numpy(), y, roll, pitch, g1, g2, float(env.vmax[i]),
                           env.last_act[i].numpy(), depth[i].numpy(), lb)
        # obs 0-3 carry noise in training (velocity 0.05 m/s, attitude 0.01 rad)
        d = np.abs(o_n - o_t[i])
        assert d[4:].max() < 1e-4, (i, np.argmax(d[4:]) + 4, d[4:].max())
        assert d[0:2].max() < 0.1 and d[2:4].max() < 0.1


def test_raycast_vs_numpy():
    pool = LY.pool(10, 9)
    env = E.NavEnv(pool, E.Cfg(n=10), seed=1)
    ang = torch.linspace(-math.pi, math.pi, 90)[None].repeat(10, 1)
    r = env._raycast(env.p, ang, env.segs).numpy()
    for i in range(10):
        li = int(env.lay[i])
        S = pool["segs"][li][:pool["nseg"][li]]
        p = env.p[i].numpy()
        for k in range(0, 90, 7):
            a = float(ang[i, k])
            best = np.inf
            for s in S:
                # brute force: march along the ray
                d = np.array([math.cos(a), math.sin(a)])
                e = s[2:] - s[:2]
                M = np.array([d, -e]).T
                if abs(np.linalg.det(M)) < 1e-9:
                    continue
                t, u = np.linalg.solve(M, s[:2] - p)
                if t > 0 and 0 <= u <= 1:
                    best = min(best, t)
            assert (np.isinf(best) and np.isinf(r[i, k])) or abs(best - r[i, k]) < 1e-3, (best, r[i, k])


def test_depth_bins_geometry():
    """A wall 3 m ahead covering only the left half of the view: left bins ~3 m, right bins clear."""
    fx, w, h = 106.0 / math.tan(1.518 / 2), 212, 120
    z = np.zeros((h, w), np.float32)
    z[:, :w // 2] = 3.0  # image left = scene left
    db = rp.DepthBins(fx, fx, 105.5, 59.5, w, h, step=1)
    b = db.bins(z, 0.0, 0.0, 2.0)
    left, right = b[:14], b[18:]
    assert np.all(np.abs(left - 3.0 / np.cos(np.abs(rp.DEPTH_AZ[:14]))) < 0.15), left
    assert np.all(np.isinf(right)), right
    # pitched 10 deg nose down: the levelled band still finds the wall (rows shift)
    b2 = db.bins(z, 0.0, math.radians(-10), 2.0)
    assert np.isfinite(b2[:14]).sum() >= 12


def test_lidar_bins():
    ang = np.radians(np.arange(0, 360, 1.0)) - math.pi
    rr = np.full(360, np.inf)
    rr[(np.abs(np.degrees(ang) - 90) < 3)] = 2.0  # something 2 m to the left
    b = rp.lidar_bins(ang, rr)
    k = int(np.argmin(b))
    assert abs(math.degrees(rp.LIDAR_AZ[k]) - 90) < 12 and abs(b[k] - 2.0) < 1e-6


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
