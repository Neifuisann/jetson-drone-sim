#!/usr/bin/env python3
"""Pure-NumPy Python 3.6.9 runtime for Wave-4 v5 Recurrent GRU-128 Indoor Nav Policy.

Designed for direct drop-in Jetson Nano (L4T 18.04 / Python 3.6.9 / NumPy) deployment
at < 0.15 ms laptop / < 1.1 ms Jetson Nano per 20 Hz control tick (< 2.5% of 1 A57 core).

Architecture (exact mirror of PyTorch `RecurrentActor` in `rl/rd_v5_train_colab.py`):
  1. Obs normalization: x = clip((obs - obs_mean) / max(obs_std, 0.25), -5, 5)   [OBS_DIM=81]
  2. Spatial encoder:   e = tanh(enc_w @ x + enc_b)                                [81 -> 128]
  3. Temporal memory:   h = GRUCell(e, h_prev)                                     [128 -> 128]
     (PyTorch nn.GRU gate order [r, z, n]:
       gi = gru_w_ih @ e + gru_b_ih; gh = gru_w_hh @ h + gru_b_hh
       r = sigmoid(gi[0:H] + gh[0:H])
       z = sigmoid(gi[H:2H] + gh[H:2H])
       n = tanh(gi[2H:3H] + r * gh[2H:3H])
       h_new = (1 - z) * n + z * h)
  4. Skip-residual head: act = clip(head_w1 @ tanh(head_w0 @ [e, h] + head_b0) + head_b1, -1, 1)

Literature basis:
  - Asymmetric Actor-Critic (Pinto et al., RSS 2018; Baisero & Amato, AAMAS 2022)
  - Recurrent GRU-128 collision-free flight (Kulkarni & Alexis, Aerial Gym / ntnu-arl/rl_nav, ICRA 2024)
  - CBF-RL rollout safety filtering + discrete-time CBF shaping (ICRA 2025)
"""
import math
import os
import sys

import numpy as np

OBS_DIM = 81
ACT_DIM = 2


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class RecurrentPolicyNP(object):
    """Pure-NumPy stateful GRU-128 policy (strict Python 3.6.9 compatible).

    Provides the exact `__call__(obs)` signature of `real/jetson/rl_policy_np.Policy`
    plus `reset()` to clear recurrent hidden state between missions/episodes.
    """

    def __init__(self, path):
        with np.load(path) as d:
            arch = str(d["arch"].item()) if "arch" in d else "mlp"
            if arch not in ("gru_v5", "gru_v6"):
                raise ValueError("Expected arch in ('gru_v5', 'gru_v6'), got %r in %s" % (arch, path))
            self.arch = arch
            self.mean = np.asarray(d["obs_mean"], dtype=np.float32)
            self.std = np.maximum(np.asarray(d["obs_std"], dtype=np.float32), 0.25)
            self.enc_w = np.asarray(d["enc_w"], dtype=np.float32)
            self.enc_b = np.asarray(d["enc_b"], dtype=np.float32)
            self.gru_w_ih = np.asarray(d["gru_w_ih"], dtype=np.float32)
            self.gru_b_ih = np.asarray(d["gru_b_ih"], dtype=np.float32)
            self.gru_w_hh = np.asarray(d["gru_w_hh"], dtype=np.float32)
            self.gru_b_hh = np.asarray(d["gru_b_hh"], dtype=np.float32)
            self.head_w0 = np.asarray(d["head_w0"], dtype=np.float32)
            self.head_b0 = np.asarray(d["head_b0"], dtype=np.float32)
            self.head_w1 = np.asarray(d["head_w1"], dtype=np.float32)
            self.head_b1 = np.asarray(d["head_b1"], dtype=np.float32)
            self.meta = str(d["meta"].item()) if "meta" in d else ""

        self.h_dim = int(self.gru_w_hh.shape[1])
        self.e_dim = int(self.enc_w.shape[0])
        assert self.mean.shape == (OBS_DIM,), "obs_mean shape %s" % (self.mean.shape,)
        assert self.gru_w_ih.shape == (3 * self.h_dim, self.e_dim)
        assert self.gru_w_hh.shape == (3 * self.h_dim, self.h_dim)
        assert self.head_w0.shape[1] == self.e_dim + self.h_dim
        assert self.head_w1.shape == (ACT_DIM, self.head_w0.shape[0])
        self.h = np.zeros(self.h_dim, dtype=np.float32)
        self._eh = np.empty(self.e_dim + self.h_dim, dtype=np.float32)

    def reset(self):
        self.h.fill(0.0)

    def __call__(self, obs):
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape != (OBS_DIM,) or not np.all(np.isfinite(arr)):
            return np.zeros(ACT_DIM, dtype=np.float32)
        x = np.clip((arr - self.mean) / self.std, -5.0, 5.0)
        e = np.tanh(self.enc_w.dot(x) + self.enc_b)
        gi = self.gru_w_ih.dot(e) + self.gru_b_ih
        gh = self.gru_w_hh.dot(self.h) + self.gru_b_hh
        H = self.h_dim
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h_new = ((1.0 - z) * n + z * self.h).astype(np.float32)
        if not np.all(np.isfinite(h_new)):
            self.h.fill(0.0)
            return np.zeros(ACT_DIM, dtype=np.float32)
        self.h = h_new
        self._eh[:self.e_dim] = e
        self._eh[self.e_dim:] = self.h
        h0 = np.tanh(self.head_w0.dot(self._eh) + self.head_b0)
        act = self.head_w1.dot(h0) + self.head_b1
        return np.clip(act, -1.0, 1.0)


def load_any_policy_np(path):
    """Auto-load either a v1..v4 feedforward `.npz` (`rl_policy_np.Policy`) or v5 `RecurrentPolicyNP`."""
    with np.load(path) as d:
        arch = str(d["arch"].item()) if "arch" in d else "mlp"
    if arch in ("gru_v5", "gru_v6"):
        return RecurrentPolicyNP(path)
    here = os.path.dirname(os.path.abspath(__file__))
    jetson_dir = os.path.abspath(os.path.join(here, "..", "real", "jetson"))
    if jetson_dir not in sys.path:
        sys.path.insert(0, jetson_dir)
    import rl_policy_np as rp  # noqa: E402
    return rp.Policy(path)


def make_v5_general_nav_controller(policy_path, waypoints_ned, **kw):
    """Instantiate production `GeneralNavController` backed by `RecurrentPolicyNP` (zero prod file edits).

    Resets recurrent hidden state cleanly whenever `GeneralNavController.reset()` is called,
    while exercising the exact production `SafetyShield`, `DepthObstacleMemory`, and NED frames!
    """
    here = os.path.dirname(os.path.abspath(__file__))
    jetson_dir = os.path.abspath(os.path.join(here, "..", "real", "jetson"))
    if jetson_dir not in sys.path:
        sys.path.insert(0, jetson_dir)
    import rl_policy_np as rp  # noqa: E402

    # Temporarily pass baseline path or construct with RecurrentPolicyNP swapped cleanly in
    pol = load_any_policy_np(policy_path)
    if isinstance(pol, RecurrentPolicyNP):
        ctl = rp.GeneralNavController.__new__(rp.GeneralNavController)
        # Initialize with a dummy Policy swap so __init__ sets all production fields identically
        orig_policy_cls = rp.Policy
        rp.Policy = lambda _p: pol
        try:
            rp.GeneralNavController.__init__(ctl, policy_path, waypoints_ned, **kw)
        finally:
            rp.Policy = orig_policy_cls
        orig_reset = getattr(ctl, "reset", None)
        if orig_reset is not None:
            def _wrapped_reset(*args, **kwargs):
                pol.reset()
                return orig_reset(*args, **kwargs)
            ctl.reset = _wrapped_reset
        return ctl
    return rp.GeneralNavController(policy_path, waypoints_ned, **kw)
