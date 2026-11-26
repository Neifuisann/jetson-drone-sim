# RL navigation policy (map-free point to point)

A small neural network that flies the drone from goal to goal (gates, gaps, a pad) using only
what it sees: VIO velocity and attitude, the direction to the next goal, D430 depth and the lidar.
Unlike the contest baseline ([competition-p2p.md](competition-p2p.md)), it is not given the
obstacle outlines, so it should cope with unknown obstacles. Trained on Kaggle's GPU in a fast 2D
sim (`rl/`), checked in the ArduPilot + Gazebo + OpenVINS loop (`sim/ap/p2p_test.py --policy`),
and packaged for the Jetson in **shadow mode only** (it logs what it would command, sends
nothing). Dated runs: [journal/2026-11_rl-policy.md](journal/2026-11_rl-policy.md).

**Status (2026-11-24):** the shipped policy (`real/jetson/rl_policy.npz` = `rl-nav-t2`, 150M steps,
0.68 GPU h) passes 80 % of 100 held-out random layouts in the training sim (16 % contact). In the
ArduPilot SITL contest course it flew 12/12 runs clean (T4, T5, 3 m/s wind + fans) when given the
baseline's map-matched position estimate: T5 in 255-258 s vs the baseline's 256-257 s, closest
0.30-0.52 m vs 0.41-0.52 m. With ArUco anchors only (no map at all) the estimate drifts 1-2 m and
1 of 12 runs was clean. `rl-nav-t3` (450M steps) is better in the training sim (84 %) but passes
closer in SITL (0.21-0.35 m). Not timed on the Jetson yet; nothing has been sent to a real FC.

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

The FC-model fit (once per FC parameter change):

```bash
python3 sim/ap/p2p_test.py --task t4 --sysid --anchors aruco --speed 2 --param WP_ACC=2.5 --tag sysid_s1 --out logs/rl
```

```bash
python3 rl/fit_fc.py logs/rl/sysid_s1/sysid.csv --plot logs/rl/sysid_s1/fit.png
```

### On the Jetson (shadow mode)

Copy the chosen `policy.npz` to `real/jetson/rl_policy.npz` (git-ignored), `real/jetson/sync.sh`,
start live VIO with depth (`./vio_bench.sh`), then beside it:

```bash
ssh jetson 'docker exec drone-ros-vio python3 /scripts/rl_shadow.py --policy /scripts/rl_policy.npz --goal 3,0'
```

Goals are in the frame of the drone when the script starts (x forward, y left); `--goal 2,0,plane:1:0:1.0`
for a gate. The CSV in `~/drone_ws/data/rl_shadow/` has, per depth frame, the pose, goal, nearest
depth, the action and the velocity it would command, and the step time.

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

Next, if this goes on: goals from gate / pad detection instead of the course map (the policy needs
goals right to ~0.5 m); training with goals that sit behind obstacles (estimate error larger than
in training) so it learns to trust its sensors; keeping the checkpoint with the best evaluation
(`train.py` keeps only the last); a real tethered test only after the shadow logs are reviewed.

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
