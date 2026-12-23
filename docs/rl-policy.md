# RL navigation policy (map-free point to point)

The v6 GRU passed 6 of 6 offline scenarios with the shield. The flight stack has no live RL control. A remembered depth hit now needs 3 consecutive valid clear frames to clear early. See the [2026-12-20 bench results](journal/2026-12-20_long-horizon-rd.md).

A small neural network that flies the drone from goal to goal (gates, gaps, a pad) using only
what it sees: VIO velocity and attitude, the direction to the next goal, D430 depth and the lidar.
Unlike the contest baseline ([competition-p2p.md](competition-p2p.md)), it is not given the
obstacle outlines, so it should cope with unknown obstacles. Trained on Kaggle's GPU in a fast 2D
sim (`rl/`), checked in the ArduPilot + Gazebo + OpenVINS loop (`sim/ap/p2p_test.py --policy`),
and packaged for the Jetson in **shadow mode only** (it logs what it would command, sends
nothing). Dated runs: [journal/2026-11_rl-policy.md](journal/2026-11_rl-policy.md).

**Status (2026-12-16 — General-Purpose Kakute H7 / PX4 v1.18 Colab GPU Release):**
- **New general-purpose policy (`rl/general_nav_policy.npz`, `352,850` B, SHA256
  `c20aa62a4f213079e868e5a95014a9a660d672ac319fde316b7488934052828d`)**: trained from scratch (`90M`
  steps on Colab Tesla `T4`, `0.55 CU`) on `6,000` 100%-BFS-solvable general-purpose layouts
  (`rl/rlnav/general_layouts.py`: `room_clutter`, `multi_room`, `u_trap_detour`, `corridor_bend`,
  `rth_return`; **`0%` Bang-C contest**) calibrated to Dec 14–15 real Kakute H7 / PX4 v1.18 System
  ID (`FC_PX4_REAL`, `rl/sysid_kakute_h7_20261215.json`, `2.83x` lower velocity RMS than `FC_PX4`).
- On `n=200` held-out general-purpose layouts (`EVAL_SEED=9999`, real Kakute H7 dynamics):
  - Raw policy (`v1_lidar`): **`80.0%` success / `6.5%` crash** (`rth_return` **`95.0% / 0.0%`**,
    `multi_room` **`95.0% / 2.5%`**, `u_trap_detour` **`95.0% / 2.5%`**, `room_clutter` `80.0% / 17.5%`).
  - Heavy drift (`v1_drift`, `0.80 m` initial bias + `6%` drift): **`79.5%` success / `6.5%` crash**
    (zero degradation under heavy VIO drift!). `v07_rth` (`0.7 m/s` + heavy drift): **`77.0% / 6.5%`**.
  - With `real/jetson/rl_policy_np.SafetyShield` (swept-capsule corridor braking + tangent-preserving
    pushback, tuned via 360k-flight CUDA MC opt `rl/mc_opt_rth_mission_20261216.json`): **`0.0%` crash**
    on `v1_lidar` (`0/200`) and `v1_drift` (`0/200`) with `minclr p10 = 0.465–0.474 m`!
  - Pure-NumPy timing (`rl_shadow.py --bench` on laptop): forward pass **`0.136 ms` med / `0.217 ms` p99**,
    full `GeneralNavController.step_exec(obs)` (matching `offboard_exec.py` `#8` contract + `SafetyShield`)
    **`0.244 ms` med / `0.413 ms` p99**; torch-vs-numpy parity `max_err = 5.36e-7`.
- Full 4-job Colab GPU report (SysID, 10,800-frame A3 pad stress-test, 360k-flight MC opt, general RL nav):
  [journal/2026-12_colab-gpu-opt.md](journal/2026-12_colab-gpu-opt.md). **Not verified yet**: live Jetson
  Nano ARM64 timing/shadow test and Gazebo Harmonic + PX4 v1.18 SITL closed-loop benchmark of
  `rl/general_nav_policy.npz`.

**Legacy contest baseline (2026-12-05, archived):** the older shipped policy (`real/jetson/rl_policy.npz`, `352,772` B, SHA256
`612408f557f10b1d9f4d405aba90a27e60099423163f100baaf8244341266c63`) is **`301M`** (`rl-nav-px4-c2`
`best_v1_lidar_policy.npz` from Kaggle T4). On `n=100` held-out layouts (`EVAL_SEED=999`): `std v1_lidar`
`0.85 / 0.11 / 0.04` (`0.67/0.28` at `2 m/s`), **`px4_drift v1_lidar` `0.76 / 0.18 / 0.06`** (up from
`0.63 / 0.33` on `rl-nav-t2` `150M` and `0.70 / 0.26` on `rl-nav-t3` `450M`; **`80.0 %`** on the `95` solvable
layouts, plateauing below `>0.80 / <0.10` due to a `5 %` `rl/rlnav/layouts.py:248-255` start/goal geometry floor,
`4 %` non-drift baseline crashes, and `16 %` memoryless `OBS_DIM=81` drift observability crashes). In Gazebo
closed-loop (`sim/ap/p2p_test.py --task t4 --seed 1`), `301M` passed **`4/4` (`c3_px4_*`)** with worst clearance
**`0.244 m`** and landing error **`<= 0.424 m`**, including surviving `2.001 m` open-loop VIO+flow drift in
`c3_px4_aruco` (where `150M` `-0.189 m` and `241M` `-0.308 m` hit `gate1_post_r`). `481M` (`rl-nav-px4-c3`) scored
`std 0.88/0.07` and `px4_drift 0.75/0.20` (`contest 0.800`) but was rejected by the Gazebo promotion gate (`0.073 m`
wall hug at `building_3` in `c4_px4_map`, `1.240 m` landing error in `c4_px4_v2_map`). Google Colab remained blocked
by HTTP `503` on `/tun/m/assign` across all polls (`2500.00` compute units untouched). Not timed live on the Jetson
Nano after merge; nothing has been sent to a real FC.

**v7 (2026-12-23), candidate, shadow only.** v6 trained on from 245M to 573M steps, 2.0 h on a Colab T4 (2.85 compute units, A100 not
available): `rl/runs/2026-12-22_colab_v7`. Same test layouts for all, success / contact:

| Case | v5 | v6 | v7 |
|---|---|---|---|
| Overall score | 0.686 | 0.699 | 0.719 |
| Lidar, 1 m/s | 0.96 / 0.02 | 0.94 / 0.025 | 0.955 / 0.01 |
| Lidar almost empty + battery sag (flight #11) | 0.47 / 0.53 | 0.555 / 0.445 | 0.725 / 0.27 |
| Same, with shield | 0.685 / 0.29 | 0.735 / 0.22 | 0.785 / 0.145 |
| Moving bystanders, with shield | 0.695 / 0.15 | 0.66 / 0.115 | 0.70 / 0.08 |
| Narrow passages, with shield | 0.79 / 0 | 0.655 / 0 | 0.65 / 0 |
| Depth camera only | 0.52 / 0.19 | 0.45 / 0.135 | 0.475 / 0.175 |

Better with little lidar and around people, not in narrow passages. The success rate in training hardly moved after 350M steps
(0.58-0.65), so more hours of the same will not help much.

## Rules for this work

- Nothing from `rl/` or `real/jetson/rl_shadow.py` sends anything to a real FC. `rl_shadow.py`
  opens no MAVLink socket at all (attitude comes from OpenVINS, not the FC).
- Commands go to an FC only after the shadow logs have been reviewed, and only tethered.

## Design

| Part | Choice | Why |
|---|---|---|
| Who flies | ArduPilot keeps attitude, motors and height; the policy sends a horizontal velocity (GUIDED, velocity-only `SET_POSITION_TARGET_LOCAL_NED`) at 15 Hz, capped at `vmax` | the FC's loops are tuned and safe; 15 Hz = the D430 / VIO rate |
| Height | a P loop on the EKF height in the bridge (vz = 0.8 x error, <= 0.5 m/s) | ArduPilot takes position, velocity or acceleration for all three axes, not a mix |
| Heading | held fixed (the course's +x), the policy never turns | turning 180 deg broke flow and VIO in the contest sim (batch 8e); return legs fly backwards, so the 360 deg lidar matters there |
| Observation (81) | velocity estimate, roll / pitch, next goal (direction, distance, pass direction, kind), the goal after it, `vmax`, last action, 32 depth bins over +-40 deg (<= 6 m), 32 lidar sectors (<= 8 m) + a lidar-present flag | all in the heading frame; `real/jetson/rl_policy_np.py` documents every entry |
| Goals | a list of (x, y, kind, pass direction, half width): plane goals (gate, gap, tunnel end) pass when the estimate crosses the plane within half width + 1 m; point goals within 1 m; the final goal within 0.3 m at < 0.3 m/s | the same rule in training, the SITL bridge and the shadow node (`rl_policy_np.Goals`) |
| Network | MLP 81-256-256-2, tanh, separate critic; obs normalised with training statistics | ~0.1 ms in numpy: no GPU or TensorRT needed on the Nano |
| Algorithm | PPO (GAE 0.95, gamma 0.99, clip 0.2, 5 epochs x 8 minibatches, lr 3e-4 decaying, initial action std 0.3, obs-normalisation std floor 0.25); 16384 envs x 32 steps per update | standard, stable with thousands of parallel envs; timeouts bootstrapped. The std floor keeps the depth / lidar inputs (1.0 = clear almost always) from blowing up near an obstacle |

### Training sim (`rl/rlnav/`)

Vectorised in torch, one 2D world per env (the FC holds the height, so the world is the
horizontal slice at 2 m: a gate is its two posts, a building a rectangle, a tunnel two walls).

| Part | Model | Numbers |
|---|---|---|
| FC velocity loop | command shaped to accel <= WP_ACC and jerk <= PSC_JERK_NE (AC_PosControl's `shape_vel_accel`, kv = jerk / accel), PI on velocity with the shaped accel fed forward, lean limit 30 deg (5.7 m/s^2), first-order attitude lag | fitted to a SITL velocity-step flight (`logs/rl/sysid_s1`, 93 s, 1-3 m/s steps + random commands): Kp 2.37, Ki 2.39, attitude lag 0.37 s, accel 2.44 m/s^2, jerk 5.7 m/s^3, delay 27 ms; rms 0.165 m/s (ArduPilot defaults: 0.281). Each randomised +-25 % per episode |
| Latency | the command acts 4-10 physics steps (67-167 ms) after the sensors | the brief's 60-170 ms |
| Estimate | position = truth + drift growing at 1-4 % of the distance flown in a slowly turning direction; goal frame heading off by up to 1.5 deg; velocity + 0.05 m/s noise | what the drone sees between ArUco fixes ([competition-p2p.md](competition-p2p.md): 4 % on flow) |
| Wind | 0-6 m/s mean (70 % of episodes), body drag 0.02-0.05 N/(m/s)^2, gusts up to 0.3 m/s^2 (1.5 s); mass 2.5-4 kg | the contest's fans are 6 m/s |
| Depth | 128 rays over +-40 deg -> 32 bins (nearest), noise 0.0077 Z^2 m, 0-8 % of bins read clear (holes), 0-1 % specks, nothing past 6 m | D4xx noise and passive-depth holes |
| Lidar | 320 rays (1.1 deg, the S2 Pro's ~330 points) -> 32 sectors, 6 Hz, 2 cm noise, 8 m; absent in 25 % of episodes | a 0.08 m gate post is hit by a ray within ~4 m |
| Collision | distance to any obstacle < 0.40 m (the 800 mm size limit's radius) ends the episode | the contest doc's clearance = distance - 0.4 m |

Layouts (`rl/rlnav/layouts.py`, levels 0-4 for the curriculum): *route* = a random polyline of
3-7 legs with a gate, a gap between two blocks, a tunnel or a waypoint at each node, plus unknown
clutter (boxes and poles, some on the straight line between goals), random heading; *contest* =
the contest course with every size and position random (3-4 buildings crossed sideways, two
offset gates with 0.95-1.1 m half openings, a 3 m tunnel, a pad), whole, part, or backwards
(heading fixed), mirrored half the time. The held-out evaluation uses 100 layouts from seed 999.

Reward per step: progress towards the current goal (a potential: distance to go, via a point in
front of a plane goal so it pulls to the right side of a gap first), +3 per goal passed, +10 at the
end, -10 for contact, -5 for getting lost (> 40 m to go), -0.5 x (0.4 m - clearance) / 0.4 when
closer than 0.4 m, -0.005 x |change of action|^2, -0.01 per step (0.067 s). The per-step costs
have to stay well under (contact penalty / episode length): with 0.05 x |change|^2 the exploration
noise alone cost more than the progress at 1 m/s and the first policy learned to crash early
(`local_easy_v0`); with -0.002 per step and -20 for contact it learned to hover in front of gates
(`local_easy_v3`). The progress potential aims 1 m past a plane goal, so crossing it pays.

## Run it

Local CPU torch (laptop; `pip --target` because venv needs sudo here):

```bash
python3 -m pip install --target rl/.torch --index-url https://download.pytorch.org/whl/cpu torch
```

```bash
PYTHONPATH=rl/.torch python3 rl/tests/test_obs.py
```

```bash
PYTHONPATH=rl/.torch python3 rl/train.py --easy --steps 1.5e6 --n-envs 128 --threads 8 --pool 2000 --out rl/runs/<date>/local_easy
```

Kaggle (GPU quota ~30 h/week, `kaggle quota`):

```bash
python3 rl/kaggle/build.py --slug rl-nav-t2 -- --steps 1.5e8 --n-envs 16384 --horizon 32 --minibatches 8 --pool 12000 --eval-every 5e7
```

```bash
kaggle kernels push -p rl/kaggle
```

```bash
rl/kaggle/wait_pull.sh rl-nav-t2 rl/runs/<date>/rl-nav-t2 120
```

Continue a run (`--resume` bundles the local checkpoint into the kernel; `--steps` is the total):

```bash
python3 rl/kaggle/build.py --slug rl-nav-t3 --resume rl/runs/2026-11-23/rl-nav-t2/run/ckpt.pt -- --steps 4.5e8 --n-envs 16384 --horizon 32 --minibatches 8 --pool 12000 --pool-seed 2 --eval-every 1e8 --curr-frac 0.3
```

The run's files land in `rl/runs/<date>/<slug>/run/`: `curves.csv/png`, `eval_final_*.json`,
`traj_final_*.png`, `ckpt.pt`, `policy.npz`. Re-export and check numpy against torch:

```bash
PYTHONPATH=rl/.torch python3 rl/export.py rl/runs/<date>/<slug>/run/ckpt.pt
```

Closed loop in ArduPilot SITL + Gazebo + OpenVINS (the policy flies box -> pad; take-off, the box
hover and the landings are the baseline's; anchors ArUco on the pads only, no course matching):

```bash
python3 sim/ap/p2p_test.py --task t4 --anchors aruco --vio-realign --policy rl/runs/<date>/<slug>/run/policy.npz
```

All the cases in the results (T4 / T5 / wind / 2 m/s, with and without the map; ~10 min per 4 runs):

```bash
python3 sim/ap/batch.py sim/ap/cases_rl.txt --p2p --parallel 4 --out logs/rl
```

Plot Gazebo closed-loop trajectories, clearances, and telemetry (`sim/ap/p2p_plot.py`):

```bash
python3 sim/ap/p2p_plot.py logs/rl_c3/c3_px4_map --out diag_plots/c3_px4_map.png
python3 sim/ap/p2p_plot.py logs/rl_c3/c3_px4_map logs/rl_c4/c4_px4_map --out diag_plots/compare.png
```

Continue a Kaggle run from an existing kernel output (`--kernel-source` mounts `/kaggle/input` to stay `< 1 MB`):

```bash
python3 rl/kaggle/build.py --slug rl-nav-px4-c2 --kernel-source neifuisan/rl-nav-px4 --resume /kaggle/input/rl-nav-px4/run/best_ckpt.pt -- --steps 2e8
```

The FC-model fit (once per FC parameter change):

```bash
python3 sim/ap/p2p_test.py --task t4 --sysid --anchors aruco --speed 2 --param WP_ACC=2.5 --tag sysid_s1 --out logs/rl
```

```bash
python3 rl/fit_fc.py logs/rl/sysid_s1/sysid.csv --plot logs/rl/sysid_s1/fit.png
```

### On the Jetson (shadow mode)

Copy the chosen `policy.npz` to `real/jetson/rl_policy.npz` (git-ignored), `real/jetson/sync.sh`,
start live VIO with depth (`./vio_bench.sh --px4 --lidar --supervisor`), then beside it:

```bash
ssh jetson 'docker exec drone-ros-vio python3 /scripts/rl_shadow.py --px4 --lidar --policy /scripts/rl_policy.npz --goal 3,0'
```

`--px4` reads the Kakute H7 EKF pose/velocity/attitude/`dist_bottom` HAGL over uXRCE-DDS and defaults
`--cam-pitch 8.6` (`DepthBins` now applies camera tilt before body roll so banking `15 deg` over a flat
floor creates `0/32` false depth bins) and `--rmin 0.35` (clearing the T810 arms/props); it still opens
**zero** publishers and sends **nothing**. Goals are in the frame of the drone when the script starts
(x forward, y left); `--goal 2,0,plane:1:0:1.0` for a gate. The CSV in `~/drone_ws/data/rl_shadow/` has,
per depth frame, the pose, goal, nearest depth, the action and the velocity it would command, and the
step time.

## Results

### Training sim (100 held-out layouts, seed 999, all levels, full disturbances)

| Policy | vmax, sensors | success / contact / timeout | contest / route layouts | closest clearance on successes, median / p10 |
|---|---|---|---|---|
| random actions | 1 m/s, lidar | 0 / 8 / 92 % | 0 / 0 % | - |
| `rl-nav-t2` (150M, shipped) | 1 m/s, depth + lidar | **80 / 16 / 4 %** | 72 / 85 % | 0.39 / 0.20 m |
| `rl-nav-t2` | 2 m/s, depth + lidar | 65 / 31 / 4 % | 58 / 70 % | 0.35 / 0.11 m |
| `rl-nav-t2` | 1 m/s, depth only | 50 / 50 / 0 % | 30 / 63 % | 0.35 / 0.09 m |
| `rl-nav-t3` (450M) | 1 m/s, depth + lidar | **84 / 11 / 5 %** | 75 / 90 % | 0.41 / 0.18 m |
| `rl-nav-t3` | 2 m/s, depth + lidar | 72 / 23 / 5 % | 68 / 75 % | 0.40 / 0.18 m |
| `rl-nav-t3` | 1 m/s, depth only | 49 / 51 / 0 % | 25 / 65 % | 0.35 / 0.08 m |

100 layouts give about +-4 %. Curves and trajectories: `rl/runs/2026-11-23/rl-nav-t2/run/` and
`rl/runs/2026-11-24/rl-nav-t3/run/` (`curves.png`, `traj_final_*.png`). Held-out success (1 m/s,
lidar) 71 / 76 / 80 / 83 / 87 / 88 / 84 % at 50 / 100 / 150 / 200 / 300 / 400 / 450M steps.
Without the lidar it is half as good at any length of training: the 87 deg depth view misses what
is beside the drone.

### SITL contest course (`sim/ap/cases_rl.txt`, `logs/rl/`)

The way back is a straight line pad -> start (the contest asks for the course on the way out
only). Policy at 1 m/s unless noted; scores from Gazebo's true pose.

| | `rl-nav-t2` + map-matched localisation | `rl-nav-t3` + map-matched localisation | `rl-nav-t2` / `t3`, ArUco only (no map) | Baseline path follower, same localisation as column 1 |
|---|---|---|---|---|
| runs | 4 T4 + 4 T5 (2 each with 3 m/s wind + fans), 2 T4 at 2 m/s | the same 10 | 4 T4 + 4 T5 + 2 T4 | 10 T4 (2026-11-22) + 2 T5 |
| clean (every element passed, no contact, landed) | **4/4 T4, 4/4 T5**, 1/2 at 2 m/s (did not land: landing code) | **10/10** | 1/10 (`rl_t4_s2`); 4 touched gate posts (2 fell), 5 missed gates or gaps | 12/12 |
| gate offset | 0.06-0.27 m | 0.08-0.38 m | - | 0.04-0.15 m |
| closest approach (all on the way out) | 0.30-0.52 m | **0.21-0.35 m** | - | 0.40-0.52 m |
| at 2 m/s | 0.32 / 0.19 m | 0.27 / 0.35 m | - | - |
| estimate error, mean | 0.09-0.17 m | 0.13-0.30 m | 0.6-2.3 m | 0.10-0.19 m |
| T4 take-off to landed | 150-153 s | 150-151 s | 155 s (the clean run) | 157-162 s |
| T5 take-off to landed | 255-258 s | 248-255 s | - | 256-257 s |
| T4 at 2 m/s | 103 s | 99 s | - | 125 s |

What this says:

- **Flying is not the problem; knowing where the goals are is.** Given a good estimate the policy
  flies the course as reliably and as fast as the path follower, without the obstacle outlines.
  With ArUco on the pads only, flow + VIO drift 1-2 m over the 60 m course and a gate is 2 m wide;
  the baseline crashed with ArUco only too.
- **It trusts the goal over its sensors.** In `rl_t4_wind_s2` the misplaced gate goal sat behind the
  real post; with 0.3 m depth ahead the policy still commanded 1 m/s forward and hit the gate.
- **t2 is shipped, not t3:** t3 is better in the training sim and at 2 m/s, but at 1 m/s (the
  real drone's indoor limit) it passed 0.1-0.2 m closer to building 3 and the gate posts in SITL.
- **Return legs:** flown backwards (heading fixed), only the lidar sees ahead. On a straight return
  that does not matter (>= 3.4 m from anything); flown back through the course it came within
  0.16 m (`rlm_t5_*`, `--return-course`).
- Policy step incl. depth binning: 1.5-2.3 ms on the laptop.

Next, if this goes on:
- **Done in code (2026-12-05, `rl/rlnav/env.py`, `rl/train.py`, `real/jetson/rl_policy_np.py`, `real/jetson/rl_shadow.py`):**
  1. **Kakute H7 PX4 dynamics (`FC_PX4`, `--fc-preset px4|mixed`)**: `log85_20000101_070920.ulg` flew with
     `MPC_TILTMAX_AIR = 15.0 deg` (`2.63 m/s^2` max lean vs ArduPilot's `30 deg = 5.66 m/s^2`),
     `MPC_ACC_HOR = 1.5 m/s^2`, `MPC_JERK_AUTO = 2.0 m/s^3`, `kp = 1.8`, `ki = 0.4`. Evaluated on the 100
     held-out layouts under `px4 + 0.8 m est_bias` (`eval_init_px4_drift_*.json`), `rl-nav-t2` dropped from
     `79 / 15 %` (succ/crash) to **`63 / 33 %`** at `1 m/s` with lidar (`56 / 39 % -> 42 / 55 %` at `2 m/s`).
  2. **Displaced-gate bias & obstacle closing-speed shaping**: `--est-bias 0.9` offsets initial `pe` in `35 %`
     of episodes (checked solvable at final hover goal), `step()` masks goal pass/success on contact steps
     (`clr < 0`), and `close_pen` penalizes radial closing velocity inside `0.50 m` clearance without
     penalizing parallel gate threading.
  3. **Best-eval checkpointing (`best_ckpt.pt` / `best_policy.npz`)**: `train.py` scores periodic evaluations
     across both standard and `px4_drift` suites and exports the best checkpoint instead of blindly overwriting
     with the final step (verified on a 4M-step CPU smoke fine-tune `rl/runs/2026-12-04/rl-nav-px4-ft`, where
     critic warm-up dipped `0.305 -> 0.230` at 4M steps and `best_policy.npz` preserved `0.305`; full 120M-step
     `16,384`-env GPU run `neifuisan/rl-nav-px4` pushed to Kaggle + `rl/colab_run.py` ready once Colab 503 clears).
  4. **2026-12-05 (`rl-nav-px4`, `-c2`, `-c3` Kaggle runs, `301M` promoted):** `301M` (`rl-nav-px4-c2`
     `best_v1_lidar_policy.npz`) raised `px4_drift v1_lidar` to `0.76 / 0.18` (`80.0 %` on `95` solvable layouts) and
     passed `4/4` Gazebo `t4` runs (`>= 0.244 m` clearance, `<= 0.424 m` landing error, surviving `2.001 m` `aruco` drift);
     `481M` (`rl-nav-px4-c3`) regressed to `0.073 m` at `building_3` and `1.240 m` landing error and was rejected.
     Breaking `< 10 %` crash on `px4_drift` requires temporal memory / scan-matching beyond `OBS_DIM=81` (plus `5 %`
     `layouts.py:248-255` geometry floor). Colab remained HTTP `503` blocked (`2500.00` units untouched).
- **Done in code (2026-12-16, Colab Pro Tesla `T4`, [journal/2026-12_colab-gpu-opt.md](journal/2026-12_colab-gpu-opt.md)):**
  1. **Real Kakute H7 / PX4 v1.18 GPU SysID (`rl/colab_sysid.py`, `rl/sysid_kakute_h7_20261215.json`)**:
     wired `FC_PX4_REAL` (`kp=2.23, ki=0.17, tau=0.126 s, acc=1.91, jerk=8.0, delay=0.040 s, c_drag=0.235, tilt=15 deg`)
     into `rl/rlnav/env.py` (`2.83x` lower held-out `log13` RMS than `FC_PX4`: `0.0381` vs `0.1080 m/s`).
  2. **General-purpose non-competition RL + `SafetyShield` + `GeneralNavController`**:
     `rl/rlnav/general_layouts.py` (100% BFS-solvable, `0%` Bang-C), `rl/colab_general_nav.py`, and
     `real/jetson/rl_policy_np.py` (`SafetyShield`, `GeneralNavController.step_exec(obs)` matching `offboard_exec.py`).
  3. **Multi-script Colab runner (`rl/colab_run.py`)**: strict GPU validation (`T4|L4|G4|A100|H100|auto`),
     stdin Python `colab exec --timeout 0`, signal trap + `finally: colab stop` + `colab sessions` leak check,
     plus `rl/colab_mc_opt.py` (360k-flight CUDA CMA-ES) and `rl/colab_pad_stress.py` (10,800-frame A3 pad stress-test).
- **Still open:** live Jetson Nano ARM64 timing/shadow test of `rl/general_nav_policy.npz`, Gazebo Harmonic +
  PX4 v1.18 SITL closed-loop comparison (`GeneralNavController` vs deterministic `mission_nav.py` / `rth.py`),
  and tethered test after reviewing `--px4` shadow logs.

### Jetson

Not measured yet (2026-11-24: the Jetson was not connected). On the laptop (`rl_shadow.py --bench`)
the forward pass takes 0.067 ms median and depth binning 1.10 ms; numpy only, so the Nano's CPU
should stay well under the 67 ms frame budget, but check before relying on it:

```bash
real/jetson/sync.sh
```

```bash
ssh jetson 'cd ~/drone_ws/scripts && python3 rl_shadow.py --bench --policy rl_policy.npz'
```
