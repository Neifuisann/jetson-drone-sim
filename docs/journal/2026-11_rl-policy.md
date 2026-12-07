# RL navigation policy: training sim, Kaggle runs, SITL checks (2026-11-23)

Topic doc: [../rl-policy.md](../rl-policy.md). Code: `rl/` (training sim, PPO, Kaggle bundler),
`sim/ap/p2p_test.py --policy / --sysid` (closed loop), `real/jetson/rl_policy_np.py` (shared numpy
policy and observation), `real/jetson/rl_shadow.py` (Jetson, shadow mode). Runs:
`rl/runs/2026-11-23/<run>/` (git-ignored), SITL logs `logs/rl/<tag>/`.

## FC velocity-loop fit (`logs/rl/sysid_s1`)

```bash
python3 sim/ap/p2p_test.py --task t4 --sysid --anchors aruco --speed 2 --param WP_ACC=2.5 --tag sysid_s1 --out logs/rl
```

```bash
python3 rl/fit_fc.py logs/rl/sysid_s1/sysid.csv --plot logs/rl/sysid_s1/fit.png
```

ArduCopter 4.8 SITL, 3 kg drone, 0.5 N gusts, WP_ACC 2.5 (the Kakute H7's value), GUIDED
velocity-only targets at 15 Hz: steps of +-1, +-2, +-3 m/s along x, +-1 along y, +-1.5 diagonal,
then 25 s of random commands (new one every 0.4-1.2 s, up to 2 m/s). 93 s, 1325 samples.

| Model | Kp | Ki | attitude lag s | accel m/s^2 | jerk m/s^3 | delay s | rms vs SITL m/s |
|---|---|---|---|---|---|---|---|
| ArduPilot defaults (PSC_NE_VEL_P 2, I 1, WP_ACC 2.5, PSC_JERK_NE 5), lag 0.15 s, 50 ms | 2.0 | 1.0 | 0.15 | 2.5 | 5.0 | 0.05 | 0.281 |
| fitted (Nelder-Mead, 3 starts) | 2.37 | 2.39 | 0.37 | 2.44 | 5.69 | 0.027 | **0.165** |

The fit keeps the 15-20 % overshoot SITL shows after each step; what is left is mostly the gusts.
The training sim uses the fitted values, each randomised +-25 % per episode.

## Bridge plumbing (`logs/rl/plumb_untrained`)

An untrained policy flown by `p2p_test.py --policy` (T4, ArUco anchors): 1874 policy steps in 131 s
of sim (14.3 Hz), policy step incl. depth binning 2.0 ms median on the laptop; the run ended on the
wall-clock limit (the untrained policy hovered). The first try failed at once: `rp` (the module)
was shadowed by a local of the same name in `fly()`; the module is now imported as `rlp`.

## Local CPU runs (easy layouts: level 0, no disturbances, 2000-layout pool)

| Run | Change | Steps | Held-out (100 level-0 layouts, deterministic) success / contact / timeout | goals passed |
|---|---|---|---|---|
| random actions | - | - | 0 / 6 / 94 % | 0 % |
| `local_easy_v0` | first reward | 1.5M | stopped: 0 % success in training, every ended episode a contact | - |
| `local_easy_v1` | per-step costs cut (|change of action|^2 0.05 -> 0.005, time 0.005 -> 0.002, contact -10 -> -20) | 1.5M | v1 lidar 0 / 18 / 82 %; v2 lidar 1 / 30 / 69 %; v1 depth only 0 / 39 / 61 % | 15 / 20 / 29 % |
| `local_easy_v2` | obs normalisation std floor 0.01 -> 0.25 | 3M | v1 lidar 4 / 10 / 86 %; v2 lidar 3 / 35 / 62 %; v1 depth 8 / 29 / 63 % | 28 / 33 / 29 % |
| `local_easy_v3` | progress potential aims 1 m past a plane goal | 3M | v1 lidar 10 / 23 / 67 %; v2 lidar 3 / 45 / 52 %; v1 depth 14 / 37 / 49 % | 32 / 32 / 38 % |
| `local_easy_v4` | initial action std 0.6 -> 0.3, time cost 0.002 -> 0.01 per step, contact -20 -> -10 | 3M | **v1 lidar 49 / 8 / 43 %; v2 lidar 34 / 20 / 46 %; v1 depth 43 / 24 / 33 %** | 67 / 60 / 57 % |

Why v0 failed: the action-change cost on the exploration noise (std 0.6 per component) averaged
~0.07 per step, more than the progress reward at 1 m/s (0.067 per step); crashing early (-10) paid
better than 600 steps of flying. Why v1 froze next to obstacles: the depth and lidar inputs are 1.0
(clear) nearly all the time, their running std fell to the 0.01 floor, and an obstacle sent them
to the -5 clip. Why v2 still timed out: it flew to each gate's centre and hovered just short of
the plane; the potential had its minimum on the plane, so nothing paid for crossing it. v3 still
hovered 1-2 m in front of gates, tunnels and gaps: with action noise of std 0.57 x vmax a noisy
pass crashed often enough that -20 made hovering the better bet, and hovering cost almost nothing
(timeouts are bootstrapped, 0.002 per step). A scripted go-to-goal controller on the same 40 level-0 layouts: route layouts
100 %, contest layouts 7 % (it cannot go round a building), so the env is solvable.

## Kaggle runs (T4 GPU)

| Run | Code state | Envs x horizon | Steps | GPU h | Steps/s | Held-out success / contact / timeout (v1 lidar; v2 lidar; v1 depth) | goals passed |
|---|---|---|---|---|---|---|---|
| `rl-nav-smoke` | as v0 (first reward) | 2048 x 64 | 4M | 0.09 | 28k | 0 / 41 / 59; 0 / 63 / 37; 0 / 79 / 21 % | - |
| `rl-nav-t1` | as v1 (old std floor, potential on the plane) | 4096 x 64 | 30M | 0.26 | 63k | 1 / 24 / 75; 0 / 38 / 62; 2 / 48 / 50 % | 32 / 30 / 38 % |
| `rl-nav-t2` | as v4 | 16384 x 32 | 150M | 0.68 | 62k (0.67 h incl. evals) | **80 / 16 / 4; 65 / 31 / 4; 50 / 50 / 0 %** | 89 / 82 / 70 % |
| `rl-nav-t3` | t2 continued, fresh layouts | 16384 x 32 | 150M -> 450M | 1.22 | 74k (69k incl. evals) | **84 / 11 / 5; 72 / 23 / 5; 49 / 51 / 0 %** | 91 / 85 / 69 % |

Steps/s scales with the number of envs (28k at 2048, 63k at 4096): the T4 is bound by kernel
launches, not arithmetic. Ray casting against only the nearest 40 of each layout's 128 segments
(at most 24 lie within 8 m in 300 layouts x 200 steps) cut the CPU step time 3x.

`rl-nav-t2` in detail (held-out: 100 layouts from seed 999, all levels 0-4, 40 contest + 60 route,
full disturbances, deterministic policy; random actions: 0 / 8 / 92 %):

| Checkpoint | v1 lidar success / contact / timeout | contest / route success | level 0 / 1 / 2 / 3 / 4 success | closest clearance on successes, median / p10 |
|---|---|---|---|---|
| 50M | 71 / 23 / 6 % | 60 / 78 % | 65 / 85 / 80 / 70 / 55 % | 0.36 / 0.08 m |
| 100M | 76 / 20 / 4 % | 68 / 82 % | 80 / 80 / 95 / 85 / 40 % | 0.40 / 0.22 m |
| 150M (final) | **80 / 16 / 4 %** | 72 / 85 % | 75 / 90 / 95 / 90 / 50 % | 0.39 / 0.20 m |
| 150M, vmax 2 m/s | 65 / 31 / 4 % | 58 / 70 % | 75 / 80 / 80 / 60 / 30 % | 0.35 / 0.11 m |
| 150M, depth only (no lidar) | 50 / 50 / 0 % | 30 / 63 % | 75 / 65 / 50 / 45 / 15 % | 0.35 / 0.09 m |

Time per metre of route on successes: 1.14 s/m at vmax 1 m/s, 0.63 s/m at 2 m/s. Training-time
success (stochastic actions, all levels) levelled at ~60 % from 60M steps; mean reward per step
still rose slowly to ~110M. The curriculum reached level 4 at 48M and full disturbances at 60M.
Curves: `rl/runs/2026-11-23/rl-nav-t2/run/curves.png`; trajectories `traj_final_*.png`.
Without the lidar the policy is half as good: on contest layouts the 87 deg depth view does not
see the buildings beside it when it threads a gap or flies a return leg backwards.

Kaggle GPU used so far this week: 1.03 h of 30 h (smoke 0.09, t1 0.26, t2 0.68).

`rl-nav-t3` (2026-11-24): `rl-nav-t2`'s checkpoint continued to 450M steps on a fresh pool of
12000 layouts (pool seed 2), full curriculum from the start (`--curr-frac 0.3`), lr restarting at
2/3 of 3e-4 and decaying (Adam state not saved). 1.21 h, **1.22 GPU h** (week total 2.25 of 30 h).

| Checkpoint | v1 lidar success / contact / timeout | v2 lidar | v1 depth only | contest / route (v1 lidar) | level 4 (v1 lidar) | clearance on successes median / p10 |
|---|---|---|---|---|---|---|
| t2 150M | 80 / 16 / 4 % | 65 / 31 / 4 % | 50 / 50 / 0 % | 72 / 85 % | 50 % | 0.39 / 0.20 m |
| t3 200M | 83 / 13 / 4 % | 66 / 29 / 5 % | 45 / 55 / 0 % | 75 / 88 % | 70 % | 0.38 / 0.17 m |
| t3 300M | 87 / 8 / 5 % | 68 / 26 / 6 % | 52 / 48 / 0 % | 82 / 90 % | 80 % | 0.40 / 0.13 m |
| t3 400M | 88 / 7 / 5 % | 72 / 23 / 5 % | 48 / 52 / 0 % | 80 / 93 % | 80 % | 0.40 / 0.15 m |
| **t3 450M (final, `policy.npz`)** | **84 / 11 / 5 %** | **72 / 23 / 5 %** | 49 / 51 / 0 % | 75 / 90 % | 65 % | 0.41 / 0.18 m |

100 layouts give about +-4 % (one standard error), so 400M vs 450M is noise; t3 beats t2 mostly at
2 m/s and on level-4 layouts. Depth only stays at ~50 %: more training does not fix a sensor
that cannot see sideways. Only the last checkpoint is kept (`ckpt.pt` is overwritten every 50
updates); keeping the best eval's would need a change to `train.py`.


## SITL closed loop with `rl-nav-t2` (2026-11-24, `logs/rl/`)

```bash
python3 sim/ap/batch.py sim/ap/cases_rl.txt --p2p --parallel 4 --out logs/rl
```

ArduCopter SITL + Gazebo + real OpenVINS, 3 kg drone, policy at vmax 1 m/s from the box to the pad
(T4) and back to the start pad (T5); take-off, box hover and landings are the baseline's code.
Policy step incl. depth binning 1.5-2.3 ms median on the laptop. Scores from Gazebo's true pose.

**Batch `rl_*`: ArUco anchors only (no course map at all), 8 runs: 1 clean.**

| Case | elements passed | gate offset max | closest approach | estimate error median / max on the course leg | flight |
|---|---|---|---|---|---|
| rl_t4_s1 | 3/5 | 2.33 m | 0.13 m (building 3) | 1.53 / 4.25 m | 175 s |
| rl_t4_s2 | **5/5** | 0.09 m | 0.45 m | 0.48 / 1.56 m | 155 s |
| rl_t4_wind_s1 | 0/2 | 2.50 m | 0.35 m | 1.84 / 3.65 m | 162 s |
| rl_t4_wind_s2 | 3/4 | 0.89 m | **-0.32 m, crashed** (gate 1) | 1.08 m before the crash | - |
| rl_t5_s1 | 7/7 | 0.47 m | 0.12 m (gate 1 post) | 0.75 / 2.17, return 1.42 / 2.73 m | 285 s |
| rl_t5_s2 | 2/6 | 3.59 m | 0.34 m | 1.45 / 4.84, return 2.48 / 4.97 m | 286 s |
| rl_t5_wind_s1 | 3/7 | 2.69 m | 0.09 m (gate 1 post) | 1.36 / 2.96, return 1.39 / 3.05 m | 269 s |
| rl_t5_wind_s2 | 9/11 | 2.49 m | -0.05 m (gate 1 post) | 1.07 / 2.77, return 1.82 / 3.06 m | 296 s |

In 7 of 8 runs the policy reached every goal by its own estimate; the estimate was 1-2 m off
(median), and a gate is 2 m wide, so it flew past gates and gaps, not through them. The baseline
with ArUco only crashed too (`t4_aruco_s1/s2`, estimate error max 1.4 m, mean 0.46-0.49 m), so a
map-free run needs better localisation than flow + VIO + pad markers, whatever flies it. The
policy runs drifted more than the baseline's (mean 0.6-2.1 vs 0.46-0.49 m; VIO fused 0-18 % vs
23-31 % of the time); not yet explained.

The crash (`rl_t4_wind_s2`, sim 134-136 s): estimate 1.6 m off sideways, so the gate opening
was beside the drone; with depth 0.42 then 0.31 m and lidar 0.27 m ahead the policy still
commanded 0.5 then 0.97 m/s forward (its goal said "through here") and hit the gate.
When goal and sensors disagree it trusts the goal: in training a goal never sits behind an obstacle.

**Batch `rlm_*`: the baseline's localisation (depth + lidar matched to the course outlines, ArUco,
re-align); the map only corrects the estimate, the policy still sees no outlines. 8 runs: 8 clean.**

| Case | elements passed | gate offset max | closest approach going out / on the return | landing error | estimate error mean / max | flight |
|---|---|---|---|---|---|---|
| rlm_t4_s1 | 5/5 | 0.11 m | 0.45 m (tunnel roof) | 0.18 m | 0.17 / 0.86 m | 150 s |
| rlm_t4_s2 | 6/6 | 0.15 m | 0.42 m (gate 1 post) | 0.14 m | 0.09 / 0.36 m | 153 s |
| rlm_t4_wind_s1 | 6/6 | 0.21 m | 0.39 m (gate 2 post) | 0.10 m | 0.13 / 0.64 m | 153 s |
| rlm_t4_wind_s2 | 6/6 | 0.27 m | 0.30 m (gate 2 post) | 0.14 m | 0.12 / 0.57 m | 152 s |
| rlm_t5_s1 | 11/11 | 0.22 m | 0.45 / 0.34 m (building 1) | 0.06 m | 0.40 / 2.70 m | 300 s |
| rlm_t5_s2 | 12/12 | 0.28 m | 0.43 / **0.16 m** (building 3) | 0.09 m | 0.23 / 1.86 m | 281 s |
| rlm_t5_wind_s1 | 12/12 | 0.28 m | 0.32 / **0.16 m** (building 1) | 0.15 m | 0.25 / 2.06 m | 280 s |
| rlm_t5_wind_s2 | 12/12 | 0.27 m | 0.33 / **0.18 m** (building 3) | 0.10 m | 0.24 / 2.34 m | 280 s |

Against the baseline (depth + lidar + ArUco, 10 runs: gate offset 0.09-0.15 m, closest 0.40-0.49 m,
T4 157-162 s, T5 281 s): as reliable (8 of 8 runs clean, every element passed) and 5-10 s faster on T4, but
less centred in the gates (0.11-0.28 m) and closer to obstacles: 0.30-0.45 m going out, 0.16-0.34 m
on the return. The return is flown backwards (heading fixed), so only the lidar sees ahead.

At 2 m/s (`rlm_t4_v2_s1/s2`, same localisation): 6/6 elements both runs, gate offset 0.22 / 0.27 m,
closest 0.32 / **0.19 m** (building 3); policy leg box -> pad 58 s (1 m/s: 109-112 s), take-off to
landed 103 s (baseline at 2 m/s: 125 s). `s2` reached the pad (estimate 0.21 m off) and was sent
LAND, but the run logged "did not land": VIO re-aligned every 2.4 s on the ground, the landing
code, not the policy. Closer passes at 2 m/s match the held-out sim (contact 16 % -> 31 %).

### Straight return (2026-11-24)

The contest asks for the buildings, gates and tunnel on the way out only; the way back is a
straight flight (the user, 2026-11-24). `p2p_test.py` T5 / T6 now fly back straight by default
(`--return-course` = before). The policy gets point goals every 7.6 m on the line pad -> start H
(it was trained on 4-12 m legs) and the final goal on the H; the line passes >= 2.4 m from the
buildings and gate 2. All `rl_t5_*` / `rlm_t5_*` above flew back through the course, so their
0.16 m return passes do not happen in the contest.

| Case (`rl-nav-t2`, 1 m/s) | elements passed | gate offset max | closest approach (where) | return leg: closest / time | landing error | take-off to landed |
|---|---|---|---|---|---|---|
| rlms_t5_s1 (map localisation) | 6/6 | 0.06 m | 0.52 m (tunnel roof) | 3.69 m / 99 s | 0.18 m | 256 s |
| rlms_t5_s2 | 6/6 | 0.10 m | 0.46 m (tunnel roof) | 3.84 m / 96 s | 0.26 m | 258 s |
| rlms_t5_wind_s1 | 6/6 | 0.20 m | 0.40 m (gate 2 post) | 3.62 m / 99 s | 0.17 m | 257 s |
| rlms_t5_wind_s2 | 6/6 | 0.27 m | 0.32 m (gate 2 post) | 3.80 m / 96 s | 0.26 m | 255 s |
| base_t5s_s1 (baseline path follower, same localisation) | 6/6 | 0.12 m | 0.41 m (gate 2 post) | 3.30 m / 94 s | 0.13 m | 257 s |
| base_t5s_s2 | 6/6 | 0.04 m | 0.52 m (tunnel roof) | 3.31 m / 92 s | 0.20 m | 256 s |
| rls_t5_s1 (ArUco only) | 4/5 | 0.63 m | **-0.13 m** (gate 2 post) | 4.42 m / 94 s | 0.29 m | 264 s |
| rls_t5_s2 | 3/4 | 1.86 m | **-0.30 m, crashed** (gate 1 post) | - | - | - |
| rls_t5_wind_s1 | 2/4 | 2.37 m | 0.06 m (building 3) | 5.68 m / 93 s | 0.18 m | 263 s |
| rls_t5_wind_s2 | 3/5 | 3.20 m | **-0.32 m** (gate 1 post), did not land | 6.79 m / 94 s | - | - |

With map localisation the policy and the path follower are now level on T5: 4/4 and 2/2 clean,
255-258 s vs 256-257 s, closest 0.32-0.52 m vs 0.41-0.52 m, all of it on the way out. The policy's
straight return is 2-7 s slower than the follower's (it eases off near each point goal). ArUco
only is no better than before: 0/4 clean, gate posts touched in 3 (the estimate 1-2 m off).

### `rl-nav-t3` in SITL (2026-11-24, straight return, map-matched localisation unless noted)

| Case | elements passed | gate offset max | closest approach (where) | estimate error mean | landing error | take-off to landed |
|---|---|---|---|---|---|---|
| t3m_t4_s1 | 5/5 | 0.15 m | 0.21 m (building 3) | 0.13 m | 0.19 m | 151 s |
| t3m_t4_s2 | 5/5 | 0.08 m | 0.30 m (building 3) | 0.13 m | 0.17 m | 151 s |
| t3m_t4_wind_s1 | 5/5 | 0.31 m | 0.29 m (gate 2 post) | 0.14 m | 0.16 m | 151 s |
| t3m_t4_wind_s2 | 5/5 | 0.30 m | 0.27 m (gate 2 post) | 0.14 m | 0.12 m | 150 s |
| t3m_t5_s1 | 5/5 | 0.16 m | 0.22 m (building 3); return 3.40 m, 98 s | 0.16 m | 0.07 m | 255 s |
| t3m_t5_s2 | 5/5 | 0.09 m | 0.35 m (building 3); return 3.65 m, 98 s | 0.17 m | 0.31 m | 254 s |
| t3m_t5_wind_s1 | 5/5 | 0.24 m | 0.33 m (gate 2 post); return 3.37 m, 95 s | 0.14 m | 0.21 m | 248 s |
| t3m_t5_wind_s2 | 5/5 | 0.38 m | 0.22 m (gate 2 post); return 3.43 m, 96 s | 0.15 m | 0.13 m | 250 s |
| t3m_t4_v2_s1 (2 m/s) | 5/5 | 0.26 m | 0.27 m (building 3) | 0.28 m | 0.31 m | 99 s |
| t3m_t4_v2_s2 (2 m/s) | 5/5 | 0.17 m | 0.35 m (building 3) | 0.30 m | 0.35 m | 99 s |
| t3_t4_s1 (ArUco only) | 2/4 | 1.78 m | 0.18 m (gate 1 post) | 1.26 m | 0.09 m | 157 s |
| t3_t4_s2 (ArUco only) | 1/3 | 2.76 m | 0.36 m | 2.26 m | pad marker not found | - |

10/10 clean with the map, 0/2 without. Against `rl-nav-t2` on the same cases t3 is a few seconds
faster (T5 248-255 vs 255-258 s, 2 m/s T4 99 vs 103 s) but passes 0.1-0.2 m closer at 1 m/s
(0.21-0.35 vs 0.30-0.52 m), mostly at building 3 and gate 2's left post. The real drone is limited
to 1 m/s indoors, so `real/jetson/rl_policy.npz` stays `rl-nav-t2`
(`rl/runs/2026-11-23/rl-nav-t2/run/policy.npz`); t3 is at `rl/runs/2026-11-24/rl-nav-t3/run/policy.npz`.

## Jetson

Not timed: the Jetson was not connected on 2026-11-23/24 (ssh to 192.168.55.1 timed out, no USB
network interface on the laptop); the user chose to skip it. On the laptop: forward pass 0.067 ms
median, depth binning 1.10 ms (`rl_shadow.py --bench`); policy step in the SITL bridge 1.5-2.3 ms.

## 2026-12-05: Kakute H7 PX4 braking model (`15 deg` tilt), displaced-gate training, `DepthBins` 3D tilt+roll fix, and Kaggle/Colab runners

1. **Gap exposed by `log85_20000101_070920.ulg` (`2026-12-04` real Kakute H7 flight):**
   - `rl-nav-t2` / `t3` were trained on ArduPilot SITL (`30 deg` lean limit = `5.66 m/s^2`, `acc = 2.44 m/s^2`,
     `jerk = 5.69 m/s^3`, `pe[0] = p[0]`). The real T810 Kakute H7 flew with `MPC_TILTMAX_AIR = 15.0 deg`
     (`2.63 m/s^2` max braking — `2.15x` weaker), `MPC_ACC_HOR = 1.50 m/s^2`, `MPC_JERK_AUTO = 2.00 m/s^3`,
     `MPC_XY_VEL_P_ACC = 1.80`, `MPC_XY_VEL_I_ACC = 0.40`.
   - Evaluating `rl-nav-t2` on the 100 held-out layouts (`seed 999`) under `FC_PX4` + `0.8 m` initial estimate offset +
     `6 %` drift (`rl/runs/2026-12-04/rl-nav-px4-ft/eval_init_px4_drift_*.json`):
     - `1 m/s` depth + lidar: **`63 %` success / `33 %` contact** (vs `79 % / 15 %` standard — **2.2x crash rate**).
     - `2 m/s` depth + lidar: **`42 %` success / `55 %` contact** (vs `56 % / 39 %` standard).
     - `1 m/s` depth only: **`33 %` success / `67 %` contact** (vs `43 % / 57 %` standard).
2. **Fixes implemented (`rl/rlnav/env.py`, `rl/train.py`, `rl/rlnav/evaluate.py`, `real/jetson/rl_policy_np.py`, `real/jetson/rl_shadow.py`, `rl/colab_run.py`):**
   - Added `FC_PX4` and `--fc-preset ap|px4|mixed` (`mixed` randomizes 50/50 between `ap` 30 deg and `px4` 15 deg per
     episode), `--est-bias` (solvable initial `pe` offset in `35 %` of episodes so gate goals sit on/behind posts),
     fixed `step()` crash-before-goal ordering (previously contacting a gate post on the plane still paid `+3.0`), and
     added radial closing-speed penalty `0.25 * v_close * ((0.5 - clr)/0.5)` inside `0.50 m` clearance.
   - Added joint (`std + px4_drift`) best-eval checkpointing (`best_ckpt.pt`, `best_policy.npz`) to `rl/train.py`. On a
     `4M`-step 6-core CPU check (`rl-nav-px4-ft`, `150.47M -> 154.5M`), critic warm-up dipped score `0.305 -> 0.230`
     (though median success clearance rose `0.36 -> 0.41 m`) and `best_policy.npz` cleanly preserved `0.305`.
   - Bundled and pushed full `120M`-step (`150.5M -> 270M`, `16,384` envs) T4 GPU kernel `neifuisan/rl-nav-px4` to
     Kaggle (`queued`; pull when complete via `PATH="$HOME/.local/bin:$PATH" bash rl/kaggle/wait_pull.sh rl-nav-px4 rl/runs/2026-12-04/rl-nav-px4`),
     and added `rl/colab_run.py` (`--check` + `finally: colab stop`) for Colab Pro/Ultra once Google's `/tun/m/assign`
     `HTTP 503` clears.
   - Fixed `DepthBins.bins()` in `real/jetson/rl_policy_np.py` to apply airframe `cam_pitch` before body `roll` (verified
     `0 / 32` false floor bins at `15 deg` roll + `8.6 deg` nose-down camera at `1.0 m` HAGL; `test_obs.py` 5/5 pass;
     `rl_shadow.py --bench` forward pass `0.081 ms` med, depth binning `1.08 ms` med), and added `--px4`, `--cam-pitch`,
     `--rmin` to `real/jetson/rl_shadow.py` (strictly shadow-only, 0 publishers).

## 2026-12-05 (M3, Cycles 1-4): Kaggle `rl-nav-px4` runs, `301M` promotion, `481M` gate rejection & `px4_drift` plateau forensics

Four hypothesis -> code -> Kaggle T4 GPU training -> `std`/`px4_drift` eval -> Gazebo `sim/ap/p2p_test.py` ->
`.png` visual-critique cycles (`sim/ap/p2p_plot.py`). Google Colab (`rl/colab_run.py --check`) remained blocked by
HTTP `503` on `/tun/m/assign` across every 15-min poll (`2500.00` compute units untouched); Kaggle pulled 3 runs
(`rl-nav-px4` `0.63 h`, `rl-nav-px4-c2` `1.00 h`, `rl-nav-px4-c3` `0.99 h`; `29.01/30.00 h` quota remaining after refresh).

**1. Code improvements (`rl/rlnav/env.py`, `rl/rlnav/ppo.py`, `rl/rlnav/evaluate.py`, `rl/train.py`, `rl/kaggle/build.py`, `sim/ap/p2p_plot.py`):**
- `env.py`: `Cfg.px4_p`, `Cfg.rand_tilt` (with `mixed` `r > 0` guard), `NavEnv.qlen = cfg.lat_hi + 4` (`14`), velocity/lag-aware
  braking horizon `d_hor` `close_pen` (`clamp(1.1*(v*t_lag + 0.5*v^2/a_eff), 0.60, 3.20)`) + quadratic `0.50 m` `clr_pen`.
- `ppo.py` & `train.py`: `PPO.update(..., vf_only=False)` (preserves `pi`/`log_std` weights & Adam moments during critic warmup),
  Adam `"opt"` checkpoint persistence, `--est-bias-p`, `--px4-p`, `--lidar-p`, `--critic-warmup`, `--resume-curr`, `n_traj=12`,
  and dual `best_ckpt.pt` + `best_v1_lidar_ckpt.pt` tracking.
- `evaluate.py`: standalone CLI with `px4_only`/`drift_only` suites (`EVAL_SEED = 999` and `SUITES["px4_drift"]` unchanged).
- `build.py`: `--kernel-source` (`/kaggle/input` mount staying under Kaggle's `< 1 MB` bundle limit) and `export.py` bundled.
- `sim/ap/p2p_plot.py`: new single-run & multi-run Gazebo trajectory/clearance/telemetry plotter.

**2. Offline benchmark progression (`n=100`, `EVAL_SEED=999`):**

| Cycle / Source | Checkpoint | Suite | `v1_lidar` (Succ/Crash/TO) | `v2_lidar` (Succ/Crash/TO) | `v1_depth` (Succ/Crash/TO) | Notes (`v1_lidar` `route` / `contest` / `clr_med`) |
|---|---|---|---|---|---|---|
| C1 Baseline | `rl-nav-t2` (`150.5M`, old prod) | `std` | `0.79 / 0.15 / 0.06` | `0.56 / 0.39 / 0.05` | `0.43 / 0.57 / 0.00` | `0.83 / 0.72 / 0.363 m` |
| C1 Baseline | `rl-nav-t2` (`150.5M`, old prod) | `px4_drift` | `0.63 / 0.33 / 0.04` | `0.42 / 0.55 / 0.03` | `0.33 / 0.67 / 0.00` | `0.62 / 0.65 / 0.348 m` |
| C1 Baseline | `rl-nav-t3` (`450.4M`) | `std` / `px4_drift` | `0.77/0.16` / `0.70/0.26` | `0.65/0.31` / `0.53/0.44` | `0.42/0.58` / `0.35/0.65` | `px4_drift`: `0.70 / 0.70 / 0.384 m` |
| C1/C2 Pull | `rl-nav-px4` (`241M` best) | `std` / `px4_drift` | `0.84/0.12` / `0.72/0.22` | `0.69/0.27` / `0.47/0.47` | `0.47/0.53` / `0.33/0.67` | (`c2 init` re-eval: `std 0.86/0.10`, `px4_drift 0.74/0.20`) |
| **C3 Pull (PROMOTED)** | **`rl-nav-px4-c2` (`301M` `best_v1_lidar`)** | **`std`** | `0.85 / 0.11 / 0.04` | `0.67 / 0.28 / 0.05` | `0.46 / 0.54 / 0.00` | `0.917 / 0.750 / 0.439 m` (`clr_p10 0.200 m`) |
| **C3 Pull (PROMOTED)** | **`rl-nav-px4-c2` (`301M` `best_v1_lidar`)** | **`px4_drift`** | **`0.76 / 0.18 / 0.06`** | `0.51 / 0.44 / 0.05` | `0.34 / 0.66 / 0.00` | **`0.767 / 0.750 / 0.354 m`** (`clr_p10 0.101 m`) |
| C4 Pull | `rl-nav-px4-c3` (`421M` mid) | `std` / `px4_drift` | **`0.90/0.05`** / `0.70/0.25` | **`0.72/0.24`** / **`0.58/0.37`** | `0.49/0.51` / `0.34/0.66` | Peak `std v1_lidar` & `px4_drift v2_lidar` |
| C4 Pull | `rl-nav-px4-c3` (`481M` `best_policy`) | `std` / `px4_drift` | `0.88/0.07` / `0.75/0.20` | `0.70/0.24` / `0.55/0.40` | **`0.53/0.47`** / **`0.37/0.63`** | `px4_drift`: `0.717 /` **`0.800`** `/ 0.384 m` (`clr_p10 0.140 m`) |

- **Cycle 1 ablation:** at `1 m/s` (`v1_lidar`), `px4_only` (`t2: 0.75/0.20`) and `drift_only` (`t2: 0.73/0.22`) degrade moderately alone
  but combine superadditively (`0.63/0.33`); at `2 m/s` (`v2_lidar`), `px4_only` (`0.38/0.56`) accounts for `100 %` of the crash jump.
- **`px4_drift` plateau forensics (`301M` `0.76/0.18`, `481M` `0.75/0.20` vs `> 0.80` / `< 0.10` target):**
  (a) **`5 %` deterministic `rl/rlnav/layouts.py:248-255` geometry floor** (`#25` spawns inside `B_last` at `d_st = -0.154 m` crashing
  at `t=0.067 s`; `#50/#75/#86` trapped inside `B_last`; `#65` `FINAL` pad at `d_gf = +0.150 m < 0.50 m` `clr_pen`) — on the `95`
  solvable layouts, `301M px4_drift` is **`76/95` (`80.0 %`)** and `421M std` is `90/95` (`94.7 %`);
  (b) **`4 %` non-drift baseline crashes** (`#39, #51, #59, #88` crash in both `std` and `px4_drift`);
  (c) **`16 %` drift/PX4/memoryless `OBS_DIM=81` observability crashes** (`est_err` median `1.07 m`, `true_err` `1.42 m`, `15 deg`
  tilt `t_lag ~ 0.63 s`). Breaking `< 10 %` crash requires temporal memory / scan-matching state estimation beyond `OBS_DIM=81`.

**3. Gazebo closed-loop verification (`sim/ap/p2p_test.py --task t4 --seed 1`) & promotion gate (`301M` retained, `481M` rejected):**

| Cycle | Tag | Policy | Config | Status (`elem`, `fail`) | `min_clr` (`at`) | `gate_dy_max` | `est_err` mean/max | `land_err` | `flight_s` |
|---|---|---|---|---|---|---:|---:|---|---:|---:|
| C1 | `c1_t2_aruco` | `150M` (`t2`) | `aruco` only, `1 m/s` | `CONTACT` (`4/6`) | **`-0.189 m`** (`gate1_post_r`) | `2.995 m` | `1.368 / 4.165 m` | `0.063 m` | `194.0 s` |
| C3 | `c3_base241m_aruco` | `241M` (`c1`) | `aruco` only, `1 m/s` | `FAIL` (`2/2`, `fell`) | **`-0.308 m`** (`gate1_post_r`) | — | `1.053 / 1.971 m` | `nan` | `341.6 s` |
| **C3** | **`c3_px4_map`** | **`301M` (PROMOTED)** | `both+depth`, `1 m/s` | **`PASS` (`5/5`)** | **`0.336 m`** (`building_2`) | `0.161 m` | `0.175 / 1.049 m` | **`0.039 m`** | `149.0 s` |
| **C3** | **`c3_px4_px4tilt_wind`** | **`301M` (PROMOTED)** | `wind=3@90+fans+PX4` | **`PASS` (`5/5`)** | **`0.244 m`** (`gate2_post_l`) | `0.346 m` | `0.208 / 1.193 m` | **`0.156 m`** | `151.0 s` |
| **C3** | **`c3_px4_v2_map`** | **`301M` (PROMOTED)** | `both+depth`, `2.0 m/s` | **`PASS` (`6/6`)** | **`0.264 m`** (`building_3`) | `0.261 m` | `0.234 / 1.275 m` | **`0.424 m`** | `100.0 s` |
| **C3** | **`c3_px4_aruco`** | **`301M` (PROMOTED)** | `aruco` only, `1 m/s` | **`PASS` (`5/5`)** | **`0.253 m`** (`building_2`) | `0.237 m` | `0.732 / 2.001 m` | **`0.290 m`** | `154.0 s` |
| C4 | `c4_px4_map` | `481M` (`c3`) | `both+depth`, `1 m/s` | `PASS` (`6/6`) | **`0.073 m`** (`building_3`) | `0.233 m` | `0.139 / 0.701 m` | `0.132 m` | `152.0 s` |
| C4 | `c4_px4_px4tilt_wind` | `481M` (`c3`) | `wind=3@90+fans+PX4` | `PASS` (`6/6`) | `0.310 m` (`building_3`) | `0.167 m` | `0.133 / 1.119 m` | `0.135 m` | `158.0 s` |
| C4 | `c4_px4_v2_map` | `481M` (`c3`) | `both+depth`, `2.0 m/s` | `PASS` (`6/6`) | `0.302 m` (`building_3`) | `0.224 m` | `0.231 / 1.264 m` | **`1.240 m`** | `95.0 s` |
| C4 | `c4_px4_aruco` | `481M` (`c3`) | `aruco` only, `1 m/s` | `PASS` (`6/6`) | **`0.139 m`** (`building_3`) | `0.119 m` | `0.952 / 2.421 m` | `0.142 m` | `157.0 s` |

- `301M` (`rl-nav-px4-c2` `best_v1_lidar_policy.npz`, `352,772 B`, SHA256 `612408f557f10b1d9f4d405aba90a27e60099423163f100baaf8244341266c63`)
  is promoted to `real/jetson/rl_policy.npz`: `4/4 PASS` in Gazebo (`>= 0.244 m` min clearance, `<= 0.424 m` landing error),
  including surviving `2.001 m` open-loop drift in `c3_px4_aruco` where `150M` and `241M` hit `gate1_post_r`.
- `481M` was rejected by Promotion Gate **G2** (`0.073 m` at `building_3` in `c4_px4_map`, `0.139 m` in `c4_px4_aruco` `< 0.22 m` floor),
  **G4** (`1.240 m` landing error in `c4_px4_v2_map` `> 0.50 m`), and Tier 2 (`mean_clr = 0.2060 m` vs `301M` `0.2742 m`).
- **Not verified:** Jetson Nano ARM64 live timing/shadow run with the new `301M` `real/jetson/rl_policy.npz` (still shadow-only; sends nothing to FC).


