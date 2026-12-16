# 2026-12-16 — Google Colab GPU System ID, Monte Carlo Optimization, Pad Vision Stress-Test, and General-Purpose PX4 v1.18 RL Policy

All 4 workloads targeted the active **Kakute H7 / PX4 v1.18 + Jetson Nano** general-purpose autonomous task drone (zero Bang-C competition tailoring), executed on Google Colab Pro (`colab-cli 0.8.0`, Tesla `T4` `16 GB` VRAM; zero leaked sessions verified via `colab sessions` after every run).

## 0. Colab Account & GPU Availability Probe

- Initial signed-in Ultra family account (`428.35` CU): `H100` rejected (no entitlement), `A100` / `L4` / `T4` returned `HTTP 503 Service Unavailable` on `POST /tun/m/assign`.
- User switched `colab-cli` to personal Colab Pro account (`200.00` CU, `0` active sessions):
  - `T4` (`16 GB` VRAM): allocates cleanly in `11.9 s` (`~1.48 CU/hr`, 1 concurrent GPU session limit).
  - `H100`: rejected (`3.8 s`, Pro entitlement).
  - `A100` (standard & `--high-mem`), `L4`, `G4`: `HTTP 503 Service Unavailable` via CLI endpoint.
- Upgraded [rl/colab_run.py](../../rl/colab_run.py) with strict `--gpu` validation (`{T4, L4, G4, A100, H100}` + `auto`), multi-script `--script` / `--data` bundling, stdin Python `colab exec --timeout 0` (fixing the positional-arg bug in the earlier CLI wrapper), signal traps + guaranteed `colab stop` in `finally:`, and automatic post-run `colab sessions` + compute-unit delta reporting.

## 1. Job 1 — GPU System Identification from Dec 14–15 Real Flights (`sysid-fast-t4`)

- **Data**: `875.9 s` (`14.6 min`) of real airborne Kakute H7 / PX4 v1.18 flight across 3 ULogs:
  - Train split (Dec 14): `fc_20261214/log0_20000101_070532.ulg` (`254.8 s` airborne, crash tail trimmed `1.5 s` before Motor 2 cutout), `fc_20261214/sess229_log100.ulg` (`296.6 s` airborne).
  - Held-out validation split (Dec 15): `fc_20261215/log13_20000101_070700.ulg` (`324.5 s` airborne, new MicoAir 70A AM32 ESC).
- **Run**: `rl/colab_sysid.py` (`128` batched CUDA starts x `220` iters on Tesla `T4`, `625.5 s`, **`0.17 CU`**, `0` active sessions). Artifact: [rl/sysid_kakute_h7_20261215.json](../../rl/sysid_kakute_h7_20261215.json).

| Subsystem | Model | Fitted Parameters | Fit RMS | Baseline / Reference |
|---|---|---|---:|---:|
| Attitude (roll/pitch) | 1st-order + delay (`att_sp -> att`) | `tau = 0.0981 s`, `delay = 0.1193 s` | `0.0022 rad` (`0.13 deg`) | `0.0169 rad` (`0.97 deg`) unlagged |
| Horizontal vel (kinematic) | 1st-order + delay (`vel_sp -> v`) | `tau = 0.0397 s`, `delay = 0.1282 s` (`0.168 s` total) | `0.0363 m/s` | `0.0493 m/s` unlagged (`rth_test.py` uses `0.20 s`) |
| Vertical vel (`vz`) | 1st-order + delay (`vz_sp -> vz`) | `tau = 0.0431 s`, `delay = 0.0655 s` | `0.0166 m/s` | `0.0178 m/s` unlagged |
| Aero drag (`16,908` samples) | `a_xy = g*tan(tilt) - c1*v` (`kg=1`) | `c_drag_lin = 0.1709 s^-1`, `c_quad = 0.223 m^-1` | `0.1186 m/s^2` | `0.1226 m/s^2` no drag |
| PX4 cascade (CV -> held-out `log13`) | `shape_vel_accel` + PI + tilt `15 deg` + drag | `kp=2.29, ki=0.14, tau=0.125 s, acc=2.02 m/s^2, jerk=8.0+ m/s^3, delay=0.040 s, c_drag=0.232 s^-1` | **`0.0381 m/s`** (val `log13`) | `0.1080 m/s` old `FC_PX4` (**`2.83x` improvement**) |
| PX4 cascade (pooled `FC_PX4_REAL`) | 3-flight pooled (clamped `jerk=8.0`) | `kp=2.23, ki=0.17, tau=0.126 s, acc=1.91 m/s^2, jerk=8.0 m/s^3, delay=0.040 s, c_drag=0.235 s^-1` | **`0.0372 m/s`** (`log13`) | `0.1080 m/s` old `FC_PX4` |
| Battery & hover thrust | `u_hover(V) = 6.686 / V - 0.0115` | `R_int = 0.0294 ohm`, slope `-0.299 V/min`, `u@16.0V = 0.406` (`T/W 2.46`), `u@14.4V = 0.453` (`T/W 2.21`) | `0.0058` thrust | `5.63 min` post-sag `16.08 V -> 3.60 V/cell` (`6.97 min -> 3.50 V/cell`) |

- **Key notes**:
  - `FC_PX4` in `rl/rlnav/env.py` previously used `tau=0.24 s` and `MPC_JERK_AUTO=2.0 m/s^3` from `log85`; Dec 14–15 Kakute H7 flights ran `MPC_JERK_AUTO=8.0 m/s^3` with a much crisper attitude loop (`tau=0.126 s`). Wired `FC_PX4_REAL` + linear drag into `rl/rlnav/env.py`.
  - Cross-checking `log13` reported hover current (`7.07 A` at `BAT1_A_PER_V=19.8`) against `log0`/`sess229` (`20.95–21.38 A`) indicates a `2.99x` scale shortfall (`~59.3 A/V` estimate; unverified without a physical clamp meter).
  - `log13` AM32 2.22 ESC temperature (`97–111 C`) was excluded from physical thermal modeling after confirming AM32 EDT ADC/PA6 telemetry artifact (`corr(ESC_V/FC_V, ESC_T) = 0.77–0.86`, root-caused to commit `1922093` / `PA6_NTC_ONLY` removal).

## 2. Job 2 — GPU Synthetic Vision Stress-Test for `pad.py` A3 Nested Pad (`pad-stress-t4`)

- **Run**: `rl/colab_pad_stress.py` rendered **`10,800` domain-randomized `640x360` equidistant fisheye frames** on Tesla `T4` (`9` suites x `1,200` frames using real `belly_calib.json` + `0.22 m` lever arm + `sim/rth/pad_A3.png`) and benchmarked `6` detector presets (`64,800` detector evaluations, `1022.7 s`, **`0.35 CU`**, `0` active sessions). Artifact: [rl/pad_stress_a3_20261216.json](../../rl/pad_stress_a3_20261216.json).

### Finding: `current_aruco` Acquisition Dead-Zone at `h = 0.90–1.65 m`
- Because ID `16` (`48 mm`) sits nested inside ID `45` (`252 mm`), `cv2.aruco` with current `pad.py` defaults (`min_edge_px=14`, `adaptiveThreshWinSizeMax=23`, `edge_tol=0.24`) detected ID `45` on only `326/1200` (`27%`) clean frames, dropping total detection to **`32%` at `h = 0.90–1.30 m`** (the exact RTH acquisition altitude) once IDs `16`/`23` shrank `< 14 px`.
- **`tuned_square_robust`** (`block=27, C=4, min_contrast=16, min_area=140, min_edge_px=11, edge_tol=0.28, agree_m=0.055`, fast linear stretch when `p95 < 110`) detected ID `45` on `964/1200` (`3.0x` more), eliminated the `0.90–1.65 m` dead-zone (`100%` across `0.25–2.05 m`), cut pose error `2.5x`, and produced **`0/1,200` (`0.000%`) false positives** on decoy tile/square floors.

| Preset (`0/1200` FP on all 6) | Mean (8 suites) | Clean `0.9–1.3 m` | Tilt `0–26 deg` | Blur `0.15–1.4 m/s` | Glare `0.25–1.25` | Shadow `0.06–0.5x` | Occ `8–55%` | Dim `12–75` | Harsh combined | Clean err med / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `current_aruco` | `67.5%` | `32%` | `62.7%` | `64.5%` | `75.5%` | `72.8%` | `58.8%` | `74.0%` | `61.5%` | `1.28 / 6.08 mm` |
| `tuned_aruco_wide` | `82.9%` | `98%` | `85.8%` | `75.8%` | `84.2%` | `93.3%` | `74.8%` | **`85.9%`** | `77.5%` | `1.37 / 8.32 mm` |
| `tuned_aruco_clahe` | `84.6%` | `100%` | `89.3%` | `78.0%` | `85.1%` | `97.1%` | `75.2%` | `78.7%` | `76.1%` | `1.03 / 6.29 mm` |
| `current_square` | `85.5%` | `100%` | `89.7%` | `83.0%` | `85.6%` | `96.5%` | `68.5%` | `77.8%` | `83.7%` | `0.69 / 1.94 mm` |
| **`tuned_square_robust`** | **`87.9%`** | **`100%`** | **`92.2%`** | **`83.4%`** | **`86.0%`** | **`99.8%`** | **`75.2%`** | `82.6%` | **`84.5%`** | **`0.69 / 1.99 mm`** |

- **Verified operating boundaries (`tuned_square_robust`)**: height `100%` on `0.25–2.05 m` (`82%` on `0.16–0.25 m`, confirming `h <= 0.30 m` `AUTO_LAND` handoff); tilt `100%` `0–18 deg`, `97%` `18–22 deg`, `54%` `22–27 deg` (`R[2,2]<0.91` cutoff at `24.5 deg`); motion blur (`15 ms`) `98–100%` for `v <= 0.60 m/s`, `79%` at `0.60–0.85 m/s`; glare `100%` up to `0.90` additive glare, `60%` white-out `0.90–1.30`; dim light `92–100%` for `peak_grey >= 30`, `71%` at `20–30`, `26%` at `12–20` (avoid blind CLAHE in very dim frames: noise amplification lowered `aruco` `85.9% -> 78.7%`).
- **Adoption**: `@rth-builder` integrated `tuned_aruco_wide` + `tuned_square_robust` fallback + conditional dim stretch directly into `real/jetson/pad.py` (`27/27` A3 locks at both 320 and 640 px, all 3 IDs `16-23-45` now locked at `1.2 m`).

## 3. Job 3 — 360,448-Flight GPU Monte Carlo & CMA-ES Obstacle-Avoidance Optimization (`mc-opt-fast-t4`)

- **Run**: `rl/colab_mc_opt.py` ran `196,608` CMA-ES training rollouts (`4,096` parallel envs/gen x `24` gens x `2` profiles) + **`163,840` held-out validation flights (`10,240 worlds x 2 seeds` x `8` candidates)** on Tesla `T4` (`949.4 s`, **`0.27 CU`**, `0` active sessions) using Dec 14–15 `FC_PX4_REAL` physics (`±20%` per-world randomization), `0.30–0.80 m` drift, wind gusts, `50–200 ms` command lag, and `5 Hz` `72`-bin polar lidar across 6 general-purpose topologies. Artifact: [rl/mc_opt_rth_mission_20261216.json](../../rl/mc_opt_rth_mission_20261216.json).

| Candidate (`10,240 x 2` held-out worlds) | Success (2-seed spread) | Contact | Held | `clr p10 / p01 / worst` | `t_med` | `pillar / wall / corr / u_trap / clutter / s_bend` |
|---|---:|---:|---:|---:|---:|---|
| `baseline_rth_1m_sidestep` (`14 deg/s`) | `8.5% (+-0.1%)` | `0.000%` | `91.5%` | `0.677 / 0.508 / 0.038 m` | `14.4 s` | `1.2 / 0.0 / 12.6 / 0.0 / 37.5 / 0.0%` |
| `rth_polar_gap_unoptimized` (`14 deg/s`) | `54.9% (+-0.1%)` | `0.000%` | `0.0%` | `0.667 / 0.558 / 0.275 m` | `25.6 s` | `97.0 / 46.4 / 31.9 / 80.7 / 71.1 / 2.0%` |
| **`rth_safe_conservative`** (`14 deg/s`) | `56.9% (+-0.4%)` | **`0.000%`** | `0.0%` | **`0.694 / 0.631 / 0.280 m`** | **`17.3 s`** | `98.9 / 52.3 / 30.0 / 83.2 / 72.1 / 3.9%` |
| **`rth_safe_balanced`** (`14 deg/s`) | **`60.3% (+-0.2%)`** | **`0.000%`** | `0.0%` | `0.669 / 0.614 / 0.280 m` | `23.8 s` | `98.8 / 59.1 / 36.7 / 86.2 / 76.0 / 4.4%` |
| `mission_agile_conservative` (`20 deg/s`) | `78.9% (+-0.0%)` | **`0.000%`** | `0.0%` | `0.480 / 0.402 / 0.275 m` | `13.7 s` | `99.9 / 83.0 / 83.0 / 99.3 / 93.4 / 15.1%` |
| **`mission_agile_balanced`** (`20 deg/s`) | **`82.1% (+-0.1%)`** | **`0.000%`** | `0.0%` | **`0.450 / 0.388 / 0.259 m`** | **`13.4 s`** | **`99.9 / 85.7 / 93.3 / 99.9 / 96.0 / 17.4%`** |
| `mission_agile_fast` (`20 deg/s`) | `82.9% (+-0.1%)` | **`0.000%`** | `0.0%` | `0.434 / 0.363 / 0.166 m` | `13.0 s` | `99.9 / 86.9 / 95.6 / 99.9 / 96.4 / 18.1%` |

- **Zero collisions (`0 / 163,840` flights)** across all swept-capsule candidates; `rth_safe_conservative` raised `p01` clearance `+0.123 m` (`0.508 -> 0.631 m`) while cutting median transit time `32%` (`25.6 -> 17.3 s`); `mission_agile_balanced` hit `99.9%` on pillars & U-traps, `96.0%` on cluttered rooms, and `93.3%` on narrow corridors at `0.450 m` `p10` clearance.
- **Architectural takeaway**: pure reactive polar-gap caps at `17–18%` on double S-bend partition walls (`multi_wp_route`), quantitatively confirming the need for 2.5D occupancy-grid A* + outbound breadcrumbs (`rth.py` / `mission_nav.py`) in multi-room buildings.
- Tuned `SafetyShield` defaults in [real/jetson/rl_policy_np.py](../../real/jetson/rl_policy_np.py) (`hard_standoff=0.92 m, soft_inflation=1.62 m, brake_gain=0.80 s^-1, repulse_speed=0.21 m/s, corridor_half_deg=23.0 deg`).

## 4. Job 4 — General-Purpose PX4 v1.18 Autonomous RL Navigation Policy (`general-nav-t4`)

- **Run**: `rl/colab_general_nav.py` trained from scratch (`90M` PPO steps, `16,384` parallel envs, `~74k sps`, `28.41 min` wall time hitting `--time-limit 0.42 h`, **`0.55 CU`**, `0` active sessions) on `6,000` 100%-BFS-solvable general-purpose layouts (`rl/rlnav/general_layouts.py`: `room_clutter`, `multi_room`, `u_trap_detour`, `corridor_bend`, `rth_return`; **`0%` Bang-C contest**) using Dec 14–15 `FC_PX4_REAL` dynamics (`±25%` per-episode randomization, `0.85 m` initial drift bias in `45%` of episodes, `1–6%` drift rate, `0.55–2.0 m/s` speed cap weighted at `1.0 m/s`, `0–3.5 m/s` wind, `85%` lidar + D430 holes).
- **Artifacts**: [rl/general_nav_policy.npz](../../rl/general_nav_policy.npz) (`352,850` B, SHA256 `c20aa62a4f213079e868e5a95014a9a660d672ac319fde316b7488934052828d`), [rl/general_nav_px4_20261216.json](../../rl/general_nav_px4_20261216.json).
- **Export & runtime verification**:
  - Torch-vs-NumPy exact parity (`rl/export.py` over `256` random obs): `max |numpy - torch| = 5.36e-7`.
  - Pure-NumPy timing (`rl_shadow.py --bench` on Ryzen 5 7530U, `n=2000`): forward pass **`0.136 ms` median / `0.217 ms` p99**; depth binning (`640x480` step 4) `1.73 ms` median / `2.39 ms` p99.
  - Full `GeneralNavController.step_exec(obs)` (observation + MLP + `SafetyShield` + NED transform, Python 3.6 AST clean): **`0.244 ms` median / `0.413 ms` p99** (`~1.3 ms` estimated on Jetson Nano vs `50 ms` 20 Hz budget; not yet measured on Nano hardware).

### 4.1 Held-Out Evaluation on `n = 200` General-Purpose Layouts (`EVAL_SEED = 9999`, `FC_PX4_REAL`)

| Suite (`n = 200`, `40`/family) | Success | Crash | Timeout | `clr med / p10` | `room_clutter` / `multi_room` / `u_trap` / `corridor_bend` / `rth_return` |
|---|---:|---:|---:|---:|---|
| `v1_lidar` (`1.0 m/s`, raw) | **`80.0%`** | `6.5%` | `13.5%` | `0.501 / 0.184 m` | `80.0 / 95.0 / 95.0 / 35.0 / 95.0%` (`rth_return` `0.0%` crash!) |
| `v1_drift` (`1.0 m/s` + `0.8 m` bias + `6%` drift, raw) | **`79.5%`** | `6.5%` | `14.0%` | `0.447 / 0.150 m` | `87.5 / 95.0 / 92.5 / 30.0 / 92.5%` |
| `v07_rth` (`0.7 m/s` + heavy drift, raw) | **`77.0%`** | `6.5%` | `16.5%` | `0.453 / 0.089 m` | `92.5 / 95.0 / 85.0 / 20.0 / 92.5%` |
| `v1_lidar + SafetyShield` (`0.95 m`) | `62.5%` | **`0.0%`** | `37.5%` | **`0.651 / 0.474 m`** | `0 / 200` collisions |
| `v1_drift + SafetyShield` (`0.95 m`) | `61.0%` | **`0.0%`** | `39.0%` | **`0.576 / 0.465 m`** | `0 / 200` collisions under `0.8 m` bias + `6%` drift |
| `v07_rth + SafetyShield` (`0.95 m`) | `64.0%` | **`0.5%`** | `35.5%` | **`0.565 / 0.422 m`** | `1 / 200` collision |
| `v1_depth` (lidar-off fallback, raw) | `35.5%` | `41.0%` | `23.5%` | `0.329 / 0.096 m` | confirms 360-deg lidar is critical for general indoor nav |

### 4.2 Head-to-Head vs Legacy `301M` Bang-C Policy & `SafetyShield` Standoff Sweep (`n = 100 x 2` seeds)

| Policy / Shield Config (`EVAL_SEED = 9999`, `seeds 5,6`) | `v1_lidar` succ (spread) / crash / `p10` | `v1_drift` succ (spread) / crash / `p10` |
|---|---|---|
| Legacy `301M` Bang-C (`real/jetson/rl_policy.npz`, raw) | `36.5% (+-11.0%)` / `19.5%` / `0.113 m` | `31.0% (+-6.0%)` / `21.0%` / `0.131 m` |
| **New `90M` General PX4 (`rl/general_nav_policy.npz`, raw)** | **`81.5% (+-3.0%)` / `5.5%`** / `0.164 m` | **`77.5% (+-1.0%)` / `6.0%`** / `0.168 m` |
| **New `90M` + `SafetyShield (0.72 m)`** (tight doorways) | **`80.0% (+-2.0%)` / `1.0%`** / `0.270 m` | **`70.5% (+-1.0%)` / `1.5%`** / `0.260 m` |
| **New `90M` + `SafetyShield (0.80 m)`** (balanced indoor) | **`75.5% (+-1.0%)` / `1.0%`** / `0.342 m` | **`69.0% (+-0.0%)` / `1.0%`** / `0.335 m` |
| **New `90M` + `SafetyShield (0.92 m)`** (zero-crash default) | **`73.0% (+-2.0%)` / `0.0%`** / **`0.429 m`** | **`62.0% (+-0.0%)` / `1.0%`** / **`0.433 m`** |

- Training on general-purpose 100%-solvable layouts + `FC_PX4_REAL` raised general indoor success by **`+45.0%` (`36.5% -> 81.5%`)** and **`+46.5%` under heavy drift (`31.0% -> 77.5%`)** while cutting crashes **`3.5x`** (`19.5% -> 5.5%`); adding `SafetyShield` cuts crashes further to **`0.0–1.0%`** (a **`19.5x` to `∞` reduction vs legacy**).

## 5. Total Colab Compute-Unit Accounting

| Session | Workload | GPU | Wall time | Compute Units | Post-run active sessions |
|---|---|---|---:|---:|---:|
| `sysid-fast-t4` | Job 1: Dec 14–15 Kakute H7 SysID | Tesla `T4` | `10.4 min` | `0.17 CU` | `0` |
| `pad-stress-t4` | Job 2: `10,800`-frame A3 pad vision stress-test | Tesla `T4` | `17.0 min` | `0.35 CU` | `0` |
| `mc-opt-fast-t4` | Job 3: `360,448`-flight CUDA CMA-ES MC opt | Tesla `T4` | `15.8 min` | `0.27 CU` | `0` |
| `general-nav-t4` | Job 4: `90M`-step general-purpose PX4 RL policy | Tesla `T4` | `28.4 min` | `0.55 CU` | `0` |
| Earlier probes / pre-opt runs | Probing + unoptimized `sysid-t4`/`mc-opt-t4` | Tesla `T4` | `~35 min` | `0.80 CU` | `0` |
| **Total** | **Balance `200.00 -> 197.86 CU`** | **Tesla `T4`** | **`~1.8 h`** | **`2.14 CU`** | **`0` leaked VMs** |

## What Was Not Verified

- No physical Jetson Nano ARM64 live timing or live shadow test of the newly trained general-purpose policy (laptop timing only; `rl_shadow.py --bench` on Jetson still required before tethered flight).
- No physical Kakute H7 flight or real printed A3 pad camera capture under real floor glare/shadows (synthetic fisheye model only).
- `BAT1_A_PER_V` estimate (`~59.3 A/V`) inferred from cross-flight hover current comparison only; needs a physical bench clamp meter.
